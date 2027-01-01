using System;
using System.Collections.Generic;
using System.IO;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;

namespace RyzenVoice {
internal sealed class Session : IDisposable {
    internal const string Endpoint="ws://127.0.0.1:46300/ws/interaction";
    readonly ClientWebSocket socket=new ClientWebSocket();
    readonly CancellationTokenSource life=new CancellationTokenSource();
    readonly Queue<string> outgoing=new Queue<string>();
    readonly JavaScriptSerializer json=new JavaScriptSerializer();
    readonly Action<Dictionary<string,object>> onEvent;
    readonly Action<string> onFailure;
    bool sending, closed, ending;
    int seq;
    internal bool Video { get; private set; }
    // Video Agent (fc=true) keeps tool calling and the one-in-flight ACK gate; Video Chat (fc=false)
    // is plain duplex: the adapter sends no tools and bypasses the gate.
    internal bool Fc { get; private set; }

    internal Session(bool video,bool fc,Action<Dictionary<string,object>> frame, Action<string> failure) {
        Video=video; Fc=fc; onEvent=frame; onFailure=failure;
        socket.Options.Proxy=null;
        socket.Options.KeepAliveInterval=TimeSpan.FromSeconds(15);
    }
    internal static object Init(bool video,bool fc) {
        return new {type="session.start",options=new {surface="desktop",muteOnConnect=false,
            video=video,fc=fc,locale="zh-CN",shareFullTextWithBackground=false}};
    }
    internal static object Pcm(byte[] data,int index) {
        return new {type="audio.chunk",seq=index,pcm16=Convert.ToBase64String(data)};
    }

    // One writer and one reader; continuations return to the window's UI context.
    internal async void Connect() {
        try {
            life.CancelAfter(10000);
            await socket.ConnectAsync(new Uri(Endpoint),life.Token);
            if(closed || ending)return;
            life.CancelAfter(Timeout.Infinite);
            Send(Init(Video,Fc));
            var block=new byte[32768];
            while(!closed && !ending) {
                using(var data=new MemoryStream()) {
                    WebSocketReceiveResult result;
                    do {
                        result=await socket.ReceiveAsync(new ArraySegment<byte>(block),life.Token);
                        if(closed || ending)return;
                        if(result.MessageType!=WebSocketMessageType.Text)
                            throw new IOException("Desktop 会话连接已关闭。");
                        if(data.Length+result.Count>2000000) throw new IOException("Desktop 消息过大。");
                        data.Write(block,0,result.Count);
                    }while(!result.EndOfMessage);
                    onEvent(json.Deserialize<Dictionary<string,object>>(Encoding.UTF8.GetString(data.ToArray())));
                }
            }
        } catch(Exception ex) { Fail(ex); }
    }

    // One video frame per second of audio (25 chunks of 40 ms): the cadence of the replay fixtures
    // and the Desktop composer. source "camera" for the native camera, "screen" for the teaching card.
    internal void Audio(byte[] pcm,string jpeg,string source) {
        if(Video && seq%25==0 && jpeg!=null)Send(new {type="video.frame",source=source,jpeg=jpeg});
        Send(Pcm(pcm,seq++));
    }
    internal void Control(string action) { Send(new { type="control",action=action }); }
    internal void Text(string text) { Send(new {type="text.input",text=text}); }

    void Send(object message) {
        if(ending || closed)return;
        if(outgoing.Count>=50)throw new IOException("本机语音发送超时，请重连。");
        outgoing.Enqueue(json.Serialize(message));
        if(!sending)WriteNext();
    }

    async void WriteNext() {
        sending=true;
        try {
            while(!closed && outgoing.Count!=0) {
                var data=Encoding.UTF8.GetBytes(outgoing.Dequeue());
                await socket.SendAsync(new ArraySegment<byte>(data),WebSocketMessageType.Text,true,life.Token);
            }
        } catch(Exception ex) { Fail(ex); }
        finally {sending=false;}
    }

    void Fail(Exception ex) {
        if(!closed && !ending) onFailure(ex.GetBaseException().Message);
    }

    internal async Task End() {
        if(closed || ending)return;
        ending=true;
        try {
            outgoing.Clear();
            if(socket.State==WebSocketState.Open) {
                life.CancelAfter(1600);
                outgoing.Enqueue(json.Serialize(new {type="session.end",keepBackground=false}));
                if(!sending) WriteNext();
                while(sending && !life.IsCancellationRequested)await Task.Delay(20);
                if(socket.State==WebSocketState.Open)
                    await socket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure,"end",life.Token);
            }
        } catch(OperationCanceledException){} catch(WebSocketException){} catch(InvalidOperationException){}
        finally { Dispose(); }
    }

    public void Dispose() {
        if(closed)return;
        closed=true;
        life.Cancel();
        socket.Dispose();
        life.Dispose();
    }
}
}
