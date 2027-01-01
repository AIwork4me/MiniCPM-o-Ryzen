using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Net.Http;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Timer=System.Windows.Forms.Timer;

namespace RyzenVoice {
internal sealed class App : Form {
    static readonly Color Ink=Color.FromArgb(21,46,46), Accent=Color.FromArgb(0,104,89),
        Paper=Color.FromArgb(243,246,244), Quiet=Color.FromArgb(72,94,96), Mist=Color.FromArgb(226,240,234);
    readonly ComboBox input=new ComboBox(),output=new ComboBox(),mode=new ComboBox(),
        camera=new ComboBox(),format=new ComboBox(),profile=new ComboBox();
    readonly PictureBox preview=new PictureBox();
    readonly CheckBox useCamera=new CheckBox();
    readonly Button camToggle=new Button(),camFormats=new Button();
    readonly Label camStatus=new Label();
    Camera cam;
    bool previewOn;
    long lastPreview;
    readonly Label server=new Label(),status=new Label(),receipt=new Label(),audioStatus=new Label(),
        loss=new Label(),card=new Label();
    readonly RichTextBox log=new RichTextBox();
    readonly ProgressBar meter=new ProgressBar();
    readonly Button test=new Button(),tone=new Button(),refresh=new Button(),call=new Button(),
        mute=new Button(),interrupt=new Button(),flip=new Button(),send=new Button(),retry=new Button();
    readonly TextBox text=new TextBox();
    readonly CheckBox useCard=new CheckBox();
    readonly Timer pump=new Timer{Interval=15},poll=new Timer{Interval=2000};
    readonly Stopwatch clock=Stopwatch.StartNew();
    readonly HttpClient http=new HttpClient(new HttpClientHandler{UseProxy=false,AllowAutoRedirect=false}){
        Timeout=TimeSpan.FromSeconds(3),MaxResponseContentBufferSize=4000000};
    Process host;
    Session session;
    Wave mic,speaker;
    long testingUntil,toneUntil,nextSilence,waitUntil,lastFrame,lastVoice,lastVideo;
    bool available,ready,muted,paused,stopping,quitting,canClose,polling;
    int seconds=30,turn=-1,ignoreThrough=-1,transcriptTurn=-1;
    string jpeg,previousRole="",hostError="";
    string backend;
    long Now {get{return clock.ElapsedMilliseconds;}}
    bool Testing {get{return testingUntil!=0;}}

    [DllImport("user32.dll")] static extern bool SetProcessDPIAware();
    [STAThread]
    static int Main(string[] args) {
        if(args.Length==1 && args[0]=="--self-test") {
            try { SelfTest(); return 0; }
            catch(Exception e) { Console.Error.WriteLine(e.ToString()); return 1; }
        }
        bool windowTest=args.Length==1 && args[0]=="--window-test";
        try {
            SetProcessDPIAware();
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            if(windowTest) {
                using(var window=new App(true)){
                    window.CreateControl();
                    window.Show();
                    Application.DoEvents();
                    if(!window.Visible || !window.test.Enabled || window.call.Enabled || window.host!=null ||
                       window.mic!=null || window.speaker!=null || window.session!=null || !window.mode.Enabled || window.mode.Items.Count!=2 ||
                       window.cam!=null || !window.camera.Enabled || window.useCamera.Checked || window.profile.SelectedIndex!=0)
                        throw new Exception("Invalid initial state");
                }
                return 0;
            }
            bool owner;
            using(var instance=new Mutex(true,@"Local\AIwork4me.MiniCPMoRyzen.Native",out owner)){
                if(!owner){MessageBox.Show("本地客户端已经打开，请切换至现有窗口。");return 0;}
                Application.Run(new App(false));
            }
            return 0;
        }catch(Exception e){if(!windowTest)MessageBox.Show(e.Message,"CPM-o 本地对话");return 1;}
    }

    static void SelfTest() {
        if(IntPtr.Size!=8 || Wave.Size!=48 || Wave.Chunk*25!=32000)throw new Exception("PCM layout");
        if(Wave.Level(new byte[64])!=0 || Wave.Level(Wave.TestTone())<30)throw new Exception("meter");
        var json=new JavaScriptSerializer();
        var init=json.DeserializeObject(json.Serialize(Session.Init(false,true))) as Dictionary<string,object>;
        var opts=(Dictionary<string,object>)init["options"];
        if((string)opts["surface"]!="desktop" || (bool)opts["video"] || !(bool)opts["fc"])throw new Exception("init");
        var agent=json.DeserializeObject(json.Serialize(Session.Init(true,true))) as Dictionary<string,object>;
        var chat=json.DeserializeObject(json.Serialize(Session.Init(false,false))) as Dictionary<string,object>;
        if(!(bool)((Dictionary<string,object>)agent["options"])["fc"] || (bool)((Dictionary<string,object>)chat["options"])["fc"] ||
           !(bool)((Dictionary<string,object>)agent["options"])["video"] || (bool)((Dictionary<string,object>)chat["options"])["video"])
            throw new Exception("modes");
        var frame=json.DeserializeObject(json.Serialize(Session.Pcm(new byte[Wave.Chunk],42))) as Dictionary<string,object>;
        if((int)frame["seq"]!=42 || Convert.FromBase64String((string)frame["pcm16"]).Length!=1280)
            throw new Exception("frame");
        if(CardJpeg(30)==CardJpeg(20))throw new Exception("cards");
        if(!new Uri(Session.Endpoint).IsLoopback)throw new Exception("host");
        var devices=Camera.List();
        if(devices.Count==0 || !devices[devices.Count-1].Synthetic)throw new Exception("camera list");
        // The synthetic source never opens hardware: it exercises JPEG encode and, with the raw
        // flag, the NV12 / YUY2 converters end to end.
        using(var cam=new Camera(devices[devices.Count-1],60,true)){
            CameraFrame f=null;
            for(int i=0;i<50 && (f=cam.Latest(100000))==null;i++)Thread.Sleep(20);
            if(f==null || f.Width!=640 || f.Height!=480)throw new Exception("camera frame");
            using(var img=Image.FromStream(new MemoryStream(Convert.FromBase64String(f.Jpeg))))
                if(img.Width!=640 || img.Height!=480)throw new Exception("camera jpeg size");
        }
        bool pass;
        Camera.FromJpeg(Convert.FromBase64String(Camera.EncodeRgb(new byte[640*480*3])),out pass);
        if(!pass)throw new Exception("passthrough");
        using(var bmp=new Bitmap(320,240))
        using(var g=Graphics.FromImage(bmp))
        using(var ms=new MemoryStream()){
            g.Clear(Color.Red);bmp.Save(ms,ImageFormat.Jpeg);
            using(var img=Image.FromStream(new MemoryStream(Convert.FromBase64String(Camera.FromJpeg(ms.ToArray(),out pass)))))
                if(pass || img.Width!=640 || img.Height!=480)throw new Exception("resize");
        }
    }

    static Font Face(float size,bool bold=false) {
        return new Font("Microsoft YaHei UI",size,bold?FontStyle.Bold:FontStyle.Regular,GraphicsUnit.Point);
    }
    static void Add(Control parent,Control c,int x,int y,int w,int h,string title) {
        c.SetBounds(x,y,w,h); c.Text=title; c.ForeColor=Ink; parent.Controls.Add(c);
        Label label=c as Label;
        if(label!=null){label.TextAlign=ContentAlignment.MiddleLeft;label.AutoEllipsis=true;}
        Button b=c as Button;
        if(b!=null){
            b.UseVisualStyleBackColor=false; b.FlatStyle=FlatStyle.Flat;b.FlatAppearance.BorderSize=0;
            b.BackColor=Mist;b.ForeColor=Accent;b.Cursor=Cursors.Hand;
        }
    }
    static Label Caption(Control p,int x,int y,int w,string s) {
        var c=new Label();Add(p,c,x,y,w,26,s);c.ForeColor=Quiet;return c;
    }
    static void Primary(Button b){b.BackColor=Accent;b.ForeColor=Color.White;b.Font=Face(11,true);}

    App(bool windowTest) {
        SuspendLayout();
        Text="CPM-o 本地对话  ·  Ryzen"; Font=Face(10);BackColor=Paper;
        AutoScaleDimensions=new SizeF(96,96);AutoScaleMode=AutoScaleMode.Dpi;
        ClientSize=new Size(956,1010);AutoScroll=true;StartPosition=FormStartPosition.CenterScreen;
        var top=new Label();Add(this,top,26,12,375,42,"CPM-o   /   本地对话");top.Font=Face(19,true);
        Caption(this,28,54,500,"MiniCPM-o 5.5     ·     Desktop Core     ·     Windows 音频");
        Add(this,server,505,21,315,38,"等待本地服务");server.TextAlign=ContentAlignment.MiddleRight;
        server.ForeColor=Accent;Add(this,retry,836,24,94,34,"重新连接");
        var left=new Panel{BackColor=Color.White};
        var right=new Panel{BackColor=Color.White};
        Add(this,left,24,92,336,850,""); Add(this,right,376,92,556,850,"");
        var device=Caption(left,18,14,140,"声音设备");device.Font=Face(13,true);
        Add(left,refresh,222,10,96,32,"刷新设备");
        Caption(left,18,51,155,"麦克风");
        input.DropDownStyle=output.DropDownStyle=ComboBoxStyle.DropDownList;
        Add(left,input,18,80,300,30,"");Add(left,meter,18,118,300,9,"");
        Add(left,test,18,141,144,36,"测试麦克风");
        var privacy=new Button();Add(left,privacy,174,141,144,36,"麦克风权限");
        Caption(left,18,189,155,"扬声器 / 耳机");
        Add(left,output,18,217,300,30,"");
        Add(left,tone,18,254,144,34,"播放测试音");
        Add(left,audioStatus,172,254,146,34,"未使用麦克风");audioStatus.ForeColor=Quiet;
        var line=new Panel{BackColor=Paper};Add(left,line,18,307,300,2,"");
        Add(left,useCard,18,318,300,34,"通话中发送耗时卡（教学样例）");
        Add(left,card,18,365,300,41,"优化前 60 秒　   优化后 30 秒");card.Font=Face(12,true);
        Add(left,flip,18,417,110,35,"切换数据");
        Caption(left,138,420,186,"不读取桌面或摄像头");
        Caption(left,18,456,300,"交互模式（下次通话生效）");
        mode.DropDownStyle=ComboBoxStyle.DropDownList;
        mode.Items.AddRange(new object[]{"视频智能体 · 工具调用","普通视频对话 · 无工具"});mode.SelectedIndex=0;
        Add(left,mode,18,482,300,30,"");
        var camTitle=Caption(left,18,522,300,"摄像头（只在你点击后才打开设备）");camTitle.Font=Face(13,true);
        camera.DropDownStyle=ComboBoxStyle.DropDownList;
        Add(left,camera,18,552,300,30,"");
        format.DropDownStyle=ComboBoxStyle.DropDownList;
        Add(left,format,18,588,300,30,"");
        Add(left,camToggle,18,626,144,36,"预览摄像头");
        Add(left,camFormats,174,626,144,36,"读取设备格式");
        var camPrivacy=new Button();Add(left,camPrivacy,18,670,300,32,"摄像头权限（Windows 设置）");
        Add(left,useCamera,18,710,300,34,"通话中发送摄像头画面（每秒 1 帧）");
        preview.BorderStyle=BorderStyle.FixedSingle;preview.SizeMode=PictureBoxSizeMode.Zoom;preview.BackColor=Color.FromArgb(28,36,44);
        Add(left,preview,18,750,300,225,"");preview.TabStop=false;
        Add(left,camStatus,18,980,300,60,"未打开摄像头");camStatus.ForeColor=Quiet;
        Caption(left,18,1046,300,"性能配置（仅开放已验证项）");
        profile.DropDownStyle=ComboBoxStyle.DropDownList;
        profile.Items.AddRange(new object[]{"Stable · 已验证（B0 引擎）","GPU Optimized · 未开放","Hybrid · 未开放","Auto · 未开放"});
        profile.SelectedIndex=0;
        Add(left,profile,18,1072,300,30,"");
        Add(right,status,20,10,516,46,"可以先测试麦克风，再开始对话。");
        status.Font=Face(10,true);status.ForeColor=Accent;
        Add(right,log,20,62,516,300,"");log.ReadOnly=true;log.DetectUrls=false;
        log.BorderStyle=BorderStyle.None;log.BackColor=Paper;log.Font=Face(11);
        log.Text="  试着说「你好，能听见我吗？」\n\n  本地录音测试不会发送声音。\n  使用耳机可减少扬声器回声。\n\n  开始通话后，Desktop 可能在本机保存语音和转写。";
        Add(right,receipt,20,370,516,40,"工具结果会显示在这里");receipt.ForeColor=Quiet;
        Add(right,text,20,419,425,32,"");text.MaxLength=2000;
        Add(right,send,455,416,81,34,"发送");
        Add(right,call,20,470,208,54,"开始通话");Primary(call);
        Add(right,mute,240,470,142,54,"静音");Add(right,interrupt,394,470,142,54,"打断回答");
        Add(right,loss,20,536,516,27,"等待 Desktop 数据");loss.ForeColor=Quiet;
        Caption(this,28,952,899,"只有点击测试或开始通话才会使用麦克风。静音和挂断都会释放输入设备。");
        Caption(this,28,978,899,"社区原生客户端   /   AIwork4me     ·     本机连接 127.0.0.1     ·     关闭窗口会停止由本窗口启动的服务。");
        Action<Button,Action> bind=(b,fn)=>b.Click+=(s,e)=>Guard(fn);
        bind(refresh,RefreshDevices);bind(test,TestInput);bind(tone,TestOutput);
        bind(privacy,()=>Process.Start(new ProcessStartInfo("ms-settings:privacy-microphone"){UseShellExecute=true}));
        bind(retry,Launch);
        bind(call,()=>{if(session!=null)Hangup("已挂断");else Dial();});
        bind(mute,ToggleMute);bind(interrupt,()=>{if(session!=null){Silence(turn);session.Control("interrupt");}});
        bind(send,SendText);
        text.KeyDown+=(s,e)=>{if(e.KeyCode==Keys.Enter){e.SuppressKeyPress=true;Guard(SendText);}};
        bind(flip,()=>{
            seconds=seconds==30?20:30; jpeg=CardJpeg(seconds);
            card.Text="优化前 60 秒　   优化后 "+seconds+" 秒";
        });
        useCard.CheckedChanged+=(s,e)=>{if(useCard.Checked && useCamera.Checked)useCamera.Checked=false;Buttons();};
        useCamera.CheckedChanged+=(s,e)=>{if(useCamera.Checked && useCard.Checked)useCard.Checked=false;Buttons();};
        bind(camToggle,ToggleCamera);bind(camFormats,RefreshFormats);
        camPrivacy.Click+=(s,e)=>Guard(()=>Process.Start(new ProcessStartInfo("ms-settings:privacy-webcam"){UseShellExecute=true}));
        camera.SelectedIndexChanged+=(s,e)=>{format.Items.Clear();};
        pump.Tick+=(s,e)=>Guard(TickAudio);
        poll.Tick+=(s,e)=>RefreshReport();
        if(!windowTest)Shown+=(s,e)=>{Guard(RefreshDevices);pump.Start();poll.Start();Guard(Launch);};
        FormClosing+=ClosingWindow;
        Buttons();
        ResumeLayout(true);
    }

    void Guard(Action fn){
        try{fn();}
        catch(Exception ex){if(session!=null)Hangup(ex.Message);else{ReleaseAudio();status.Text=ex.Message;Buttons();}}
    }
    void Buttons(){
        bool idle=session==null && !stopping && !quitting;
        test.Enabled=idle && toneUntil==0;
        tone.Enabled=refresh.Enabled=input.Enabled=output.Enabled=idle && !Testing && toneUntil==0;
        test.Text=Testing?"停止测试":"测试麦克风";
        call.Enabled=!stopping && !quitting && !Testing && toneUntil==0 && (session!=null || available);
        call.Text=session!=null?"挂断":stopping?"正在挂断…":"开始通话";
        call.BackColor=session==null?Accent:Color.FromArgb(157,57,41);
        mute.Enabled=interrupt.Enabled=send.Enabled=text.Enabled=ready && session!=null && !stopping;
        mute.Text=muted?"取消静音":"静音";
        useCard.Enabled=mode.Enabled=idle;flip.Enabled=useCard.Checked && !stopping;
        camera.Enabled=camFormats.Enabled=useCamera.Enabled=profile.Enabled=idle && !Testing;
        camToggle.Text=cam!=null?"停止预览":"预览摄像头";
        camToggle.Enabled=!Testing && (cam!=null || idle);
        retry.Enabled=host==null && idle;
    }

    void RefreshCameras(){
        var selected=camera.SelectedIndex;
        var devices=Camera.List();
        camera.DataSource=devices;
        if(selected>=0 && selected<devices.Count)camera.SelectedIndex=selected;
        else if(devices.Count>1)camera.SelectedIndex=0;
        format.Items.Clear();
        camStatus.Text=cam==null?"未打开摄像头":"预览中 · "+cam.Format+" · "+cam.Frames+" 帧";
    }
    void ToggleCamera(){
        if(cam!=null){ReleaseCamera();status.Text="摄像头已关闭。";Buttons();return;}
        if(!PreviewCamera())return;
        status.Text="摄像头预览中。勾选“通话中发送摄像头画面”后开始通话，每秒发送 1 帧。";Buttons();
    }
    bool PreviewCamera(){
        var device=camera.SelectedItem as CameraDevice;
        if(device==null){status.Text="请先选择摄像头。";return false;}
        try{
            cam=new Camera(device,30,device.Synthetic && (ModifierKeys&Keys.Shift)!=0);
            previewOn=true;lastPreview=0;
            camStatus.Text="预览中 · "+cam.Format;
            return true;
        }catch(Exception ex){cam=null;camStatus.Text=ex.Message;status.Text="无法打开摄像头："+ex.Message;return false;}
    }
    void RefreshFormats(){
        var device=camera.SelectedItem as CameraDevice;
        if(device==null)return;
        if(cam!=null)ReleaseCamera();
        format.Items.Clear();
        foreach(var f in Camera.Formats(device))format.Items.Add(f);
        camStatus.Text=format.Items.Count==0?"未读到格式（设备被占用或不支持 MJPG/NV12/YUY2/RGB32）":"已读取 "+format.Items.Count+" 种格式；默认自动选择 640x480 MJPG";
    }
    void ReleaseCamera(){
        if(cam!=null){var c=cam;cam=null;previewOn=false;try{c.Dispose();}catch{}}
        if(preview.Image!=null){preview.Image.Dispose();preview.Image=null;}
        camStatus.Text="未打开摄像头";
    }
    void RefreshDevices(){
        input.DataSource=Wave.Devices(true);output.DataSource=Wave.Devices(false);
        RefreshCameras();
        status.Text=input.Items.Count>1?"请选择输入设备，先测试说话时的电平。":"未找到麦克风，请接入后刷新。";
    }
    uint Selected(ComboBox list){
        Device item=list.SelectedItem as Device;
        if(item==null)throw new InvalidOperationException("请先选择声音设备。");
        return item.Id;
    }
    void OpenMic(){
        if(mic!=null)return;
        mic=new Wave(true,Selected(input),16000);
        lastFrame=Now;lastVoice=0;audioStatus.Text="麦克风已开启";
    }
    void CloseMic(){
        if(mic!=null){mic.Dispose();mic=null;}
        meter.Value=0;audioStatus.Text="麦克风已关闭";
    }
    void ReleaseAudio(){
        CloseMic();
        if(speaker!=null){speaker.Dispose();speaker=null;}
        toneUntil=testingUntil=0;
    }
    void TestInput(){
        if(Testing){
            CloseMic();testingUntil=0;
            status.Text=lastVoice!=0?"检测到麦克风信号。可开始通话。":"未检测到明显声音，请检查输入设备、音量和麦克风权限。";
        }else{
            OpenMic();testingUntil=Now+8000;
            status.Text="请说一句话，观察音量条。8 秒后自动释放麦克风。";
        }
        Buttons();
    }
    void TestOutput(){
        speaker=new Wave(false,Selected(output),24000);speaker.Play(Wave.TestTone());
        toneUntil=Now+1000;status.Text="已提交短提示音。听不到时请检查输出设备与系统音量。";Buttons();
    }
    void TickAudio(){
        if(speaker!=null)speaker.Drain();
        if(cam!=null){
            if(cam.Error!=null){string e=cam.Error;ReleaseCamera();status.Text=e;Buttons();}
            else if(Now-lastPreview>=100){
                lastPreview=Now;
                var f=cam.Latest(previewOn?1500:100000);
                if(f!=null)try{using(var ms=new MemoryStream(Convert.FromBase64String(f.Jpeg))){using(var img=Image.FromStream(ms)){var old=preview.Image;preview.Image=new Bitmap(img);if(old!=null)old.Dispose();}}}
                    catch{}
                camStatus.Text=(previewOn?"预览中 · ":"采集中 · ")+cam.Format+" · "+cam.Frames+" 帧"+(cam.Dropped>0?" · 丢 "+cam.Dropped:"");
            }
        }
        if(toneUntil!=0 && Now>=toneUntil){ReleaseAudio();Buttons();}
        if(Testing && Now>=testingUntil){TestInput();return;}
        if(session!=null && !ready && Now>waitUntil){Hangup("模型准备超时，请重连。");return;}
        if(mic!=null){
            for(int i=0;i<20;i++){
                byte[] chunk=mic.Drain();if(chunk==null)break;
                lastFrame=Now;
                meter.Value=Wave.Level(chunk);
                if(meter.Value>10)lastVoice=Now;
                if(!Testing && ready && !muted && !paused && session!=null)session.Audio(chunk,VideoFrame(),cam!=null?"camera":"screen");
                if(mic==null)break;
            }
            if(Now-lastFrame>3000)throw new IOException("未收到麦克风数据，请检查设备和权限后重试。");
            if(mic!=null && !Testing && lastVoice==0 && Now>waitUntil+4000)
                audioStatus.Text="暂无输入信号";
            else if(mic!=null && lastVoice!=0)audioStatus.Text="已收到采音信号";
        }else if(ready && muted && !paused && session!=null){
            for(int n=0;n<10 && Now>=nextSilence;n++){
                session.Audio(new byte[Wave.Chunk],VideoFrame(),cam!=null?"camera":"screen");nextSilence+=40;
                if(session==null)break;
            }
        }
    }

    static string CardJpeg(int after) {
        using(var image=new Bitmap(768,432))
        using(var g=Graphics.FromImage(image))
        using(var f=new Font("Microsoft YaHei UI",46,FontStyle.Bold,GraphicsUnit.Pixel))
        using(var sub=new Font("Microsoft YaHei UI",28,FontStyle.Regular,GraphicsUnit.Pixel))
        using(var file=new MemoryStream()){
            g.Clear(Paper);g.DrawString("同一任务耗时   ·   教学样例",sub,Brushes.DimGray,66,34);
            g.DrawString("优化前     60 秒",f,Brushes.Black,66,126);
            g.DrawString("优化后     "+after+" 秒",f,Brushes.DarkGreen,66,255);
            image.Save(file,ImageFormat.Jpeg);
            return Convert.ToBase64String(file.ToArray());
        }
    }

    // The JPEG for the next second: the newest camera frame (at most 1.5 s old) when the camera is
    // running, else the teaching card. Called once per audio chunk; Session sends it once per second.
    string VideoFrame(){
        if(cam==null)return jpeg;
        var f=cam.Latest(1500);
        if(f!=null)lastVideo=Now;
        return f!=null?f.Jpeg:null;
    }
    void Dial(){
        if(!available || Testing || stopping)return;
        jpeg=useCard.Checked?CardJpeg(seconds):null;
        if(useCamera.Checked && cam==null && !PreviewCamera()){status.Text="无法打开摄像头：请取消“通话中发送摄像头画面”或换一个设备。";Buttons();return;}
        ready=paused=muted=false;turn=ignoreThrough=transcriptTurn=-1;
        previousRole="";log.Clear();text.Clear();
        status.Text="模型准备中，请等候就绪后再说话。";waitUntil=Now+300000;
        // 0 = Video Agent (tools, current behaviour), 1 = Video Chat (plain duplex, no tools).
        session=new Session(useCard.Checked || cam!=null,mode.SelectedIndex!=1,Frame,Hangup);
        Buttons();session.Connect();
    }
    void ToggleMute(){
        if(session==null || !ready)return;
        if(!muted){
            muted=true;CloseMic();nextSilence=Now;
            status.Text="已静音，输入设备已释放。";
            session.Control("mute");
        }else{
            OpenMic();muted=false;waitUntil=Now;
            status.Text="已取消静音。";session.Control("unmute");
        }
        Buttons();
    }
    void SendText(){
        if(session!=null && ready && text.Text.Trim()!=""){
            session.Text(text.Text.Trim());text.Clear();
        }
    }
    void Silence(int through){
        ignoreThrough=Math.Max(ignoreThrough,through);
        if(speaker!=null)speaker.Clear();
    }
    static string Get(Dictionary<string,object> d,string name){
        object value;
        return d.TryGetValue(name,out value)?Convert.ToString(value):"";
    }
    static bool Flag(Dictionary<string,object> d,string name){
        return Get(d,name)=="True";
    }
    static int Number(Dictionary<string,object> d,string name,int fallback){
        int n;return Int32.TryParse(Get(d,name),out n)?n:fallback;
    }

    void Frame(Dictionary<string,object> e){
        if(session==null || stopping)return;
        string type=Get(e,"type");
        if(type=="session.state"){
            if(Get(e,"error")!=""){Hangup(Get(e,"error"));return;}
            if(!Flag(e,"active")){if(ready)Hangup("对话已经结束。");return;}
            if(Flag(e,"interrupted"))Silence(Number(e,"interruptedTurn",turn));
            bool wasPaused=paused;
            paused=Flag(e,"audioInputPaused") || Flag(e,"switching");
            if(wasPaused && !paused)nextSilence=Now;
            if(!ready && Get(e,"backendPhase")=="ready" && !paused && !Flag(e,"muted")){
                OpenMic();ready=true;waitUntil=Now;
                status.Text="已连接，请说话。";Buttons();
            }
            if(ready && paused)status.Text="模型准备中，已暂停发送麦克风数据。";
            if(ready && !paused && wasPaused)status.Text=muted?"已静音。":"已连接，请说话。";
        }else if(type=="unit.tick" && !muted && !paused){
            string lane=Get(e,"lane");
            status.Text=lane=="speak"?"正在回答":lane=="tool_call"?"正在核对数据":lane=="think"?"正在思考":"正在听";
        }else if(type=="audio.out"){
            int t=Number(e,"turn",-1);
            if(t>=0 && t<=ignoreThrough)return;
            turn=Math.Max(turn,t);
            int rate=Number(e,"sampleRate",24000);
            if(speaker!=null && speaker.Rate!=rate){speaker.Dispose();speaker=null;}
            if(speaker==null)speaker=new Wave(false,Selected(output),rate);
            speaker.Play(Convert.FromBase64String(Get(e,"pcm")));
        }else if(type=="transcript.delta"){
            string role=Get(e,"role");
            int t=Number(e,"turn",-1);
            if(role=="assistant" && t>=0 && t<=ignoreThrough)return;
            if(role=="assistant")turn=Math.Max(turn,t);
            if(log.TextLength>50000){log.Clear();previousRole="";}
            if(previousRole!=role || (t>=0 && transcriptTurn!=t)){
                if(log.TextLength>0)log.AppendText("\n\n");
                log.SelectionColor=role=="user"?Quiet:Accent;
                log.AppendText(role=="user"?"我    ":"MiniCPM    ");
                previousRole=role;transcriptTurn=t;
            }
            log.SelectionColor=Ink;log.AppendText(Get(e,"text"));log.ScrollToCaret();
        }
    }

    async void Hangup(string reason){
        if(stopping || session==null)return;
        stopping=true;ready=false;
        var old=session;session=null;
        ReleaseAudio();status.Text=reason;Buttons();
        if(cam!=null && !previewOn)ReleaseCamera();
        try {await old.End();}
        catch(Exception ex){status.Text="连接已关闭。"+ex.Message;}
        finally {stopping=false;muted=false;Buttons();}
    }

    async void RefreshReport(){
        if(polling || !available || quitting)return;
        polling=true;
        try{
            var json=new JavaScriptSerializer{MaxJsonLength=4000000};
            var board=json.Deserialize<Dictionary<string,object>>(await http.GetStringAsync("http://127.0.0.1:8765/state"));
            if(quitting)return;
            if(Get(board,"id")=="002-speed" && !Flag(board,"rehearsal") && Number(board,"seq",0)>0)
                receipt.Text="演示台 #"+Get(board,"seq")+"   "+Get(board,"title")+"   "+Get(board,"note");
            var metric=json.Deserialize<Dictionary<string,object>>(await http.GetStringAsync(
                "http://127.0.0.1:46300/api/v1/metrics/events?kind=unit_dropped&limit=500"));
            if(quitting)return;
            var rows=metric["data"] as System.Collections.ICollection;
            if(rows==null || Number(metric,"code",-1)!=0)throw new IOException();
            loss.Text="本次服务 · 后端丢弃 "+rows.Count+(rows.Count==500?"+":"")+" 个输入单元"
                +(rows.Count>0?"　 建议短句，稍作停顿。":"");
        }catch(Exception){if(!quitting)loss.Text="暂时无法读取演示台或后端丢帧记录。";}
        finally {polling=false;}
    }

    void Launch(){
        if(host!=null || quitting)return;
        string dir=AppDomain.CurrentDomain.BaseDirectory;
        string helper=Path.Combine(dir,"host.py");
        if(!File.Exists(helper))throw new FileNotFoundException("请把 host.py 保留在客户端目录中。");
        if(backend==null){
            string config=Path.Combine(dir,"backend.txt");
            backend=File.Exists(config)?File.ReadAllText(config,Encoding.UTF8).Trim():Path.GetFullPath(Path.Combine(dir,".."));
        }
        string settings=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "AIwork4me","CPMoRyzen","backend.txt");
        if(!File.Exists(Path.Combine(backend,"desktop_first.py")) && File.Exists(settings))
            backend=File.ReadAllText(settings,Encoding.UTF8).Trim();
        if((ModifierKeys & Keys.Shift)!=0 || !File.Exists(Path.Combine(backend,"desktop_first.py"))){
            using(var pick=new OpenFileDialog{Title="选择已部署的 Desktop 启动器（PR #10 工作树）",Filter="Desktop 启动器|desktop_first.py"}){
                if(pick.ShowDialog()!=DialogResult.OK){server.Text="未连接，仍可测试设备";return;}
                if(!String.Equals(Path.GetFileName(pick.FileName),"desktop_first.py",StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException("请选取已部署的 desktop_first.py。");
                backend=Path.GetDirectoryName(pick.FileName);
                Directory.CreateDirectory(Path.GetDirectoryName(settings));
                File.WriteAllText(settings,backend,Encoding.UTF8);
            }
        }
        server.Text="正在启动本机服务…";hostError="";
        var info=new ProcessStartInfo("python.exe","-u -X utf8 \""+helper+"\""){
            WorkingDirectory=backend,UseShellExecute=false,CreateNoWindow=true,RedirectStandardInput=true,
            RedirectStandardOutput=true,RedirectStandardError=true,StandardOutputEncoding=Encoding.UTF8,
            StandardErrorEncoding=Encoding.UTF8};
        var child=new Process{StartInfo=info,EnableRaisingEvents=true,SynchronizingObject=this};
        child.OutputDataReceived+=(s,e)=>{
            if(host!=child || quitting || (e.Data!="OWNED" && e.Data!="ATTACHED"))return;
            available=true;server.Text=e.Data=="OWNED"?"本机服务已启动":"已连接现有的本机服务";
            Buttons();RefreshReport();
        };
        child.ErrorDataReceived+=(s,e)=>{
            if(host==child && e.Data!=null && e.Data.StartsWith("ERROR "))hostError=e.Data.Substring(6);
        };
        child.Exited+=(s,e)=>{
            if(host!=child || quitting)return;
            host=null;available=false;server.Text="服务已断开，可重新连接";
            string message=hostError==""?"请检查 .local/first/native-start.log 及启动环境。":hostError;
            if(session!=null)Hangup(message);else status.Text=message;
            Buttons();child.Dispose();
        };
        try {
            child.Start();host=child;child.BeginOutputReadLine();child.BeginErrorReadLine();
        }catch{host=null;child.Dispose();server.Text="无法启动本机服务";throw;}
        Buttons();
    }

    async void ClosingWindow(object sender,FormClosingEventArgs e){
        if(canClose)return;
        e.Cancel=true;
        if(quitting)return;
        quitting=true;pump.Stop();poll.Stop();
        if(session!=null)Hangup("正在结束会话…");
        ReleaseAudio();ReleaseCamera();Buttons();
        for(int i=0;i<100 && stopping;i++)await Task.Delay(20);
        if(host!=null){
            try{host.StandardInput.Close();}catch(IOException){}catch(InvalidOperationException){}
            host.Dispose();
        }
        http.Dispose();canClose=true;
        BeginInvoke(new Action(Close));
    }
}
}
