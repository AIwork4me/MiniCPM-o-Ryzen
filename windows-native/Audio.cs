using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

// Windows PCM device streams. Only the UI thread touches a stream. Polling WHDR_DONE
// avoids callbacks from an audio driver into the managed UI during device teardown.
namespace RyzenVoice {
internal sealed class Device {
    internal readonly uint Id;
    readonly string title;
    internal Device(uint id, string name) { Id=id; title=name; }
    public override string ToString() { return title; }
}

internal sealed class Wave : IDisposable {
    const string Lib = "winmm.dll";
    [StructLayout(LayoutKind.Sequential, Pack=2)]
    struct Format {
        public ushort tag, channels;
        public uint samples, bytes;
        public ushort align, bits, extra;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct Header {
        public IntPtr data;
        public uint length, recorded;
        public UIntPtr user;
        public uint flags, loops;
        public IntPtr next, reserved;
    }
    [DllImport(Lib)] static extern uint waveInGetNumDevs();
    [DllImport(Lib)] static extern uint waveOutGetNumDevs();
    [DllImport(Lib, ExactSpelling=true)] static extern uint waveInGetDevCapsW(UIntPtr id, IntPtr caps, uint size);
    [DllImport(Lib, ExactSpelling=true)] static extern uint waveOutGetDevCapsW(UIntPtr id, IntPtr caps, uint size);
    [DllImport(Lib)] static extern uint waveInOpen(out IntPtr h, uint id, ref Format f, IntPtr cb, IntPtr context, uint flags);
    [DllImport(Lib)] static extern uint waveOutOpen(out IntPtr h, uint id, ref Format f, IntPtr cb, IntPtr context, uint flags);
    [DllImport(Lib)] static extern uint waveInPrepareHeader(IntPtr h, IntPtr b, uint size);
    [DllImport(Lib)] static extern uint waveInUnprepareHeader(IntPtr h, IntPtr b, uint size);
    [DllImport(Lib)] static extern uint waveInAddBuffer(IntPtr h, IntPtr b, uint size);
    [DllImport(Lib)] static extern uint waveInStart(IntPtr h);
    [DllImport(Lib)] static extern uint waveInReset(IntPtr h);
    [DllImport(Lib)] static extern uint waveInClose(IntPtr h);
    [DllImport(Lib)] static extern uint waveOutPrepareHeader(IntPtr h, IntPtr b, uint size);
    [DllImport(Lib)] static extern uint waveOutUnprepareHeader(IntPtr h, IntPtr b, uint size);
    [DllImport(Lib)] static extern uint waveOutWrite(IntPtr h, IntPtr b, uint size);
    [DllImport(Lib)] static extern uint waveOutReset(IntPtr h);
    [DllImport(Lib)] static extern uint waveOutClose(IntPtr h);

    internal static readonly uint Size=(uint)Marshal.SizeOf(typeof(Header));
    internal const int Chunk=1280; // 40 ms, 16000 Hz mono PCM16
    readonly Queue<IntPtr> pending=new Queue<IntPtr>();
    readonly bool capture;
    IntPtr handle;
    int queued;
    internal int Rate { get; private set; }

    internal static List<Device> Devices(bool input) {
        var list=new List<Device> {new Device(uint.MaxValue,"跟随 Windows 默认设备")};
        uint size=input?80u:84u;
        IntPtr buf=Marshal.AllocHGlobal((int)size);
        try {
            uint total=input?waveInGetNumDevs():waveOutGetNumDevs();
            for(uint i=0;i<total;i++) {
                uint rc=input?waveInGetDevCapsW(new UIntPtr(i),buf,size):waveOutGetDevCapsW(new UIntPtr(i),buf,size);
                if(rc==0) list.Add(new Device(i,(i+1)+"  "+Marshal.PtrToStringUni(IntPtr.Add(buf,8),32).TrimEnd('\0')));
            }
        } finally { Marshal.FreeHGlobal(buf); }
        return list;
    }

    void Check(uint rc) {
        if(rc==0) return;
        string why = rc==4?"设备正被占用，请关闭独占录音或播放的应用。":
                     rc==32?"设备不接受所需的 PCM 格式，请换一个设备。":
                     rc==2?"设备已断开，请刷新列表。":
                     capture?"检查 Windows 麦克风权限、静音开关和默认输入。":"请检查 Windows 声音输出设置。";
        throw new InvalidOperationException((capture?"麦克风":"扬声器")+"错误 "+rc+"　"+why);
    }

    internal Wave(bool input,uint device,int rate) {
        capture=input;
        if(rate<8000 || rate>96000) throw new ArgumentOutOfRangeException("rate");
        Rate=rate;
        var f=new Format{tag=1,channels=1,samples=(uint)rate,bytes=(uint)rate*2,align=2,bits=16};
        Check(input ? waveInOpen(out handle,device,ref f,IntPtr.Zero,IntPtr.Zero,0)
                    : waveOutOpen(out handle,device,ref f,IntPtr.Zero,IntPtr.Zero,0));
        if(!input) return;
        try {
            for(int i=0;i<20;i++) Submit(null);
            Check(waveInStart(handle));
        } catch { Dispose(); throw; }
    }

    void Submit(byte[] pcm) {
        int length=capture?Chunk:pcm.Length;
        var ptr=Marshal.AllocHGlobal((int)Size+length);
        var h=new Header{data=IntPtr.Add(ptr,(int)Size),length=(uint)length};
        Marshal.StructureToPtr(h,ptr,false);
        if(!capture) Marshal.Copy(pcm,0,h.data,length);
        uint rc=capture?waveInPrepareHeader(handle,ptr,Size):waveOutPrepareHeader(handle,ptr,Size);
        if(rc!=0){ Marshal.FreeHGlobal(ptr); Check(rc); }
        pending.Enqueue(ptr);
        queued+=length;
        Check(capture?waveInAddBuffer(handle,ptr,Size):waveOutWrite(handle,ptr,Size));
    }

    internal void Play(byte[] pcm) {
        if(capture || handle==IntPtr.Zero || pcm.Length==0 || pcm.Length%2!=0)
            throw new InvalidOperationException("音频格式异常");
        Drain();
        if(queued+pcm.Length>Rate*2*15) throw new InvalidOperationException("播放积压超过 15 秒，请重新连接输出设备。");
        Submit(pcm);
    }

    // Consume a completed capture buffer, or free completed playback buffers.
    internal byte[] Drain() {
        while(pending.Count>0) {
            var ptr=pending.Peek();
            var h=(Header)Marshal.PtrToStructure(ptr,typeof(Header));
            if((h.flags&1)==0) break;
            if(capture) {
                if(h.recorded!=Chunk) throw new InvalidOperationException("麦克风数据中断，请刷新设备。");
                byte[] data=new byte[Chunk];
                Marshal.Copy(h.data,data,0,data.Length);
                Marshal.WriteInt32(ptr,12,0); // dwBytesRecorded
                Check(waveInAddBuffer(handle,ptr,Size));
                pending.Enqueue(pending.Dequeue());
                return data;
            }
            Check(waveOutUnprepareHeader(handle,ptr,Size));
            queued-=(int)h.length;
            Marshal.FreeHGlobal(pending.Dequeue());
        }
        return null;
    }

    internal void Clear() {
        if(!capture && handle!=IntPtr.Zero) {
            Check(waveOutReset(handle));
            Drain();
        }
    }

    public void Dispose() {
        if(handle==IntPtr.Zero)return;
        if(capture) waveInReset(handle); else waveOutReset(handle);
        while(pending.Count>0) {
            var ptr=pending.Dequeue();
            uint rc=capture?waveInUnprepareHeader(handle,ptr,Size):waveOutUnprepareHeader(handle,ptr,Size);
            // Never free a buffer if a malfunctioning driver still owns it.
            if(rc==0) Marshal.FreeHGlobal(ptr);
        }
        if(capture) waveInClose(handle); else waveOutClose(handle);
        handle=IntPtr.Zero;
    }

    internal static int Level(byte[] data) {
        int peak=0;
        for(int i=0;i+1<data.Length;i+=2) peak=Math.Max(peak,Math.Abs((int)BitConverter.ToInt16(data,i)));
        return peak==0 ? 0 : Math.Max(0,Math.Min(100,(int)(100+40*Math.Log10(peak/32768.0))));
    }

    internal static byte[] TestTone() {
        var data=new byte[24000]; // half-second, 24 kHz with short fades
        for(int i=0;i<data.Length/2;i++) {
            double gain=Math.Min(1,Math.Min(i,11999-i)/480.0);
            short value=(short)(3200*gain*Math.Sin(2*Math.PI*523.25*i/24000));
            data[i*2]=(byte)value; data[i*2+1]=(byte)(value>>8);
        }
        return data;
    }
}
}
