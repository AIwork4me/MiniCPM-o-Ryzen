// Windows CI only. No audio devices, WebView, external service or user profile.
using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.WebSockets;
using System.Threading;
using System.Threading.Tasks;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace RyzenVoice {
internal static class Loopback {
    static readonly JavaScriptSerializer Json=new JavaScriptSerializer();
    static readonly CancellationTokenSource Timeout=new CancellationTokenSource(30000);
    static void Check(bool ok,string label) {if(!ok)throw new IOException(label);}
    static async Task<Dictionary<string,object>> Receive(WebSocket ws,string kind) {
        byte[] bytes=new byte[32768];
        var message=await ws.ReceiveAsync(new ArraySegment<byte>(bytes),Timeout.Token);
        Check(message.EndOfMessage && message.MessageType==WebSocketMessageType.Text,"framing");
        var data=Json.Deserialize<Dictionary<string,object>>(Encoding.UTF8.GetString(bytes,0,message.Count));
        Check((string)data["type"]==kind,"expected "+kind);
        return data;
    }
    static async Task Reply(WebSocket ws,object value){
        byte[] data=Encoding.UTF8.GetBytes(Json.Serialize(value));
        // Fragment every message, including a 24 kHz test tone.
        await ws.SendAsync(new ArraySegment<byte>(data,0,9),WebSocketMessageType.Text,false,Timeout.Token);
        await ws.SendAsync(new ArraySegment<byte>(data,9,data.Length-9),WebSocketMessageType.Text,true,Timeout.Token);
    }

    static async Task CheckCall(HttpListener listener,bool video){
        var accepted=listener.GetContextAsync();
        var gotVoice=new TaskCompletionSource<bool>();
        bool receivedText=false;
        var tone=Wave.TestTone();
        Session client=null;
        using(Timeout.Token.Register(()=>gotVoice.TrySetCanceled()))
        using(client=new Session(video,frame=>{
            switch((string)frame["type"]){
                case "session.state":
                    Check((string)frame["backendPhase"]=="ready","ready");
                    client.Audio(new byte[Wave.Chunk],video?"sample-frame":null);
                    client.Control("mute");client.Control("unmute");
                    client.Text("测试文字");
                    break;
                case "transcript.delta":
                    receivedText=(string)frame["text"]=="测试回复"; break;
                case "audio.out":
                    gotVoice.TrySetResult(receivedText && (string)frame["pcm"]==Convert.ToBase64String(tone));
                    break;
            }
        },error=>gotVoice.TrySetException(new IOException(error)))){
            client.Connect();
            var first=await Task.WhenAny(accepted,gotVoice.Task,Task.Delay(10000));
            if(first==gotVoice.Task)await gotVoice.Task;
            Check(first==accepted,"connect timeout");
            var request=await accepted;
            Check(request.Request.RawUrl=="/ws/interaction","wrong route");
            using(var peer=(await request.AcceptWebSocketAsync(null)).WebSocket){
                var init=await Receive(peer,"session.start");
                var options=(Dictionary<string,object>)init["options"];
                Check((bool)options["video"]==video && (bool)options["fc"] && (string)options["surface"]=="desktop","init");
                await Reply(peer,new {type="session.state",active=true,muted=false,backendPhase="ready"});
                if(video)Check((string)(await Receive(peer,"video.frame"))["jpeg"]=="sample-frame","card");
                var pcm=await Receive(peer,"audio.chunk");
                Check((int)pcm["seq"]==0 && Convert.FromBase64String((string)pcm["pcm16"]).Length==1280,"PCM16");
                Check((string)(await Receive(peer,"control"))["action"]=="mute","mute");
                Check((string)(await Receive(peer,"control"))["action"]=="unmute","unmute");
                Check((string)(await Receive(peer,"text.input"))["text"]=="测试文字","text upload");
                await Reply(peer,new {type="transcript.delta",role="assistant",text="测试回复"});
                await Reply(peer,new {type="audio.out",pcm=Convert.ToBase64String(tone),sampleRate=24000});
                Check(await gotVoice.Task,"downlink");
                client.Control("interrupt");
                Check((string)(await Receive(peer,"control"))["action"]=="interrupt","interrupt");
                var ending=client.End();
                await Receive(peer,"session.end");
                await ending;
            }
        }
        Console.WriteLine("PASS .NET loopback, video="+video+" / mic, mute, text, fragmented audio, interrupt, end");
    }

    [STAThread]
    static int Main(){
        int exitCode=1;
        using(var form=new Form())
        using(var listener=new HttpListener()){
            listener.Prefixes.Add("http://127.0.0.1:46300/");
            listener.Start();
            form.Shown+=async (sender,e)=>{
                try {
                    await CheckCall(listener,false);
                    await CheckCall(listener,true);
                    exitCode=0;
                }catch(Exception ex){Console.Error.WriteLine(ex);}
                finally{form.Close();}
            };
            Application.Run(form);
        }
        return exitCode;
    }
}
}
