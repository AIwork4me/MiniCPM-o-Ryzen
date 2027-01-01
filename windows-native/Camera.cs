// Camera capture for the native client through Media Foundation (Source Reader, synchronous mode).
// No browser, no WebView, no extra package: the COM interfaces below are declared by hand with the
// vtable order of the Windows SDK headers (10.0.26100 mfidl.h / mfreadwrite.h / mfobjects.h).
// A device is only opened by an explicit user action (preview, or a call with "send camera" on);
// List() reads device names without starting capture. MJPG 640x480 frames pass through untouched;
// other formats (NV12, YUY2, RGB32) or sizes are converted, resized to 640x480 and encoded with GDI+
// at quality 80 - the geometry of the replay packets and the Desktop composer.
using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Imaging;
using System.Drawing.Drawing2D;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;

namespace RyzenVoice {
internal sealed class CameraDevice {
    internal int Index;
    internal string Name,Id;
    internal bool Synthetic;
    public override string ToString(){return Name;}
}

internal sealed class CameraFrame {
    internal string Jpeg;
    internal long CapturedMs;
    internal int Sequence,Width,Height;
    internal bool Passthrough,Consumed;
}

internal sealed class Camera : IDisposable {
    internal const int Width=640,Height=480;
    readonly object gate=new object();
    readonly CameraDevice device;
    readonly int fps;
    readonly bool synthetic;
    readonly bool syntheticRaw;
    IMFActivate activate;
    IMFMediaSource source;
    IMFSourceReader reader;
    Guid subtype;
    int stride;
    Thread thread;
    volatile bool stopping;
    CameraFrame latest;
    long frames,dropped;
    string error;
    int reopen;
    internal string Error {get{return error;}}
    internal bool Running {get{return thread!=null && thread.IsAlive;}}
    internal long Frames {get{return frames;}}
    internal long Dropped {get{return dropped;}}
    internal string Format {get;private set;}

    // synthetic: a generated test source (never opens a device); syntheticRaw forces the pixel
    // conversion path so the self-test covers NV12/YUY2/RGB32 without hardware.
    internal Camera(CameraDevice device,int fps,bool syntheticRaw=false) {
        this.device=device;this.fps=fps;synthetic=device.Synthetic;this.syntheticRaw=syntheticRaw;
        MF.Ref();
        Start();
    }

    void Start() {
        if(synthetic) {
            Format="synthetic 640x480 "+fps+" fps"+(syntheticRaw?" (raw path)":"");
            thread=new Thread(SyntheticLoop){IsBackground=true};thread.Start();return;
        }
        IMFActivate chosen=null;
        foreach(var pair in MF.Enumerate()) {
            if(pair.Item2.Id==device.Id)chosen=pair.Item1;else Marshal.ReleaseComObject(pair.Item1);
        }
        if(chosen==null)throw new InvalidOperationException("找不到摄像头："+device.Name);
        try {
            activate=chosen;
            object obj;
            Marshal.ThrowExceptionForHR(activate.ActivateObject(ref MF.IID_IMFMediaSource,out obj));
            source=(IMFMediaSource)obj;
            IMFAttributes attr;MF.MFCreateAttributes(out attr,1);
            attr.SetUINT32(ref MF.MF_SOURCE_READER_DISABLE_DXVA,1);
            IMFSourceReader r;
            Marshal.ThrowExceptionForHR(MF.MFCreateSourceReaderFromMediaSource(source,attr,out r));
            reader=r;
            Marshal.ReleaseComObject(attr);
            Marshal.ThrowExceptionForHR(reader.SetStreamSelection(MF.FIRST_VIDEO_STREAM,1));
            string format;
            IMFMediaType type=ChooseType(out format);
            Format=format;
            Marshal.ThrowExceptionForHR(reader.SetCurrentMediaType(MF.FIRST_VIDEO_STREAM,IntPtr.Zero,type));
            int s;
            stride=type.GetUINT32(ref MF.MF_MT_DEFAULT_STRIDE,out s)==0 && s!=0?Math.Abs(s):Width;
            type.GetGUID(ref MF.MF_MT_SUBTYPE,out subtype);
            Marshal.ReleaseComObject(type);
            thread=new Thread(Loop){IsBackground=true};thread.Start();
        } catch { Release();throw; }
    }

    // Prefer MJPG at 640x480 (the bytes are the frame), then any convertible 640x480 format, then
    // the largest convertible format not above 1280x720.
    IMFMediaType ChooseType(out string description) {
        IMFMediaType bestJpeg=null,bestSize=null,bestAny=null;
        for(uint i=0;;i++) {
            IMFMediaType t;int hr=reader.GetNativeMediaType(MF.FIRST_VIDEO_STREAM,i,out t);
            if(hr!=0 || t==null)break;
            Guid sub;t.GetGUID(ref MF.MF_MT_SUBTYPE,out sub);
            ulong size;t.GetUINT64(ref MF.MF_MT_FRAME_SIZE,out size);
            int w=(int)(size>>32),h=(int)(size&0xffffffff);
            if(!MF.Convertible(sub) || w<320 || h<240) {Marshal.ReleaseComObject(t);continue;}
            if(w==Width&&h==Height) {
                if(sub==MF.MFVideoFormat_MJPG && bestJpeg==null)bestJpeg=t;
                else if(bestSize==null)bestSize=t;
                else Marshal.ReleaseComObject(t);
            } else if(w<=1280 && h<=720 && (bestAny==null || Area(w,h)>Area(bestAny))) bestAny=t;
            else Marshal.ReleaseComObject(t);
        }
        var best=bestJpeg ?? bestSize ?? bestAny;
        if(best==null)throw new InvalidOperationException("摄像头没有可用格式（需要 MJPG / NV12 / YUY2 / RGB32，至少 320x240）。");
        description=Describe(best);
        if(best!=bestJpeg && best!=bestSize && bestJpeg!=null)Marshal.ReleaseComObject(bestJpeg);
        if(best!=bestJpeg && best!=bestSize && bestSize!=null)Marshal.ReleaseComObject(bestSize);
        return best;
    }
    static int Area(IMFMediaType t) {ulong size;t.GetUINT64(ref MF.MF_MT_FRAME_SIZE,out size);return (int)(size>>32)*(int)(size&0xffffffff);}
    static int Area(int w,int h){return w*h;}
    static string Describe(IMFMediaType t) {
        Guid sub;t.GetGUID(ref MF.MF_MT_SUBTYPE,out sub);
        ulong size;t.GetUINT64(ref MF.MF_MT_FRAME_SIZE,out size);
        ulong rate=0;t.GetUINT64(ref MF.MF_MT_FRAME_RATE,out rate);
        int den=(int)(rate&0xffffffff);
        return ((int)(size>>32))+"x"+((int)(size&0xffffffff))+" "+(den>0?((int)(rate>>32))/den:0)+" fps "+MF.Name(sub);
    }

    void Loop() {
        while(!stopping) {
            int flags;long time;IntPtr samplePtr;
            int hr=reader.ReadSample(MF.FIRST_VIDEO_STREAM,0,IntPtr.Zero,out flags,out time,out samplePtr);
            if(hr<0){Fail(hr,null);return;}
            if(samplePtr==IntPtr.Zero) {
                if((flags&MF.READERF_ENDOFSTREAM)!=0){Fail(-1,"视频流已结束");return;}
                if((flags&MF.READERF_ERROR)!=0){Fail(-1,"设备报告错误");return;}
                continue;   // stream tick: no frame this time
            }
            try {
                string jpeg=null;bool pass=false;
                using(var sample=new ComPtr(samplePtr)) {
                    IMFMediaBuffer buffer;Marshal.ThrowExceptionForHR(((IMFSample)sample.Object).ConvertToContiguousBuffer(out buffer));
                    using(var buf=new ComPtr(buffer)) {
                        IntPtr data;uint max,len;
                        Marshal.ThrowExceptionForHR(((IMFMediaBuffer)buf.Object).Lock(out data,out max,out len));
                        try {
                            if(subtype==MF.MFVideoFormat_MJPG) {
                                var bytes=new byte[len];Marshal.Copy(data,bytes,0,(int)len);
                                jpeg=FromJpeg(bytes,out pass);
                            } else {
                                var rgb=new byte[Width*Height*3];
                                Convert(data,(int)len,subtype,stride,rgb);
                                jpeg=EncodeRgb(rgb);
                            }
                        } finally {((IMFMediaBuffer)buf.Object).Unlock();}
                    }
                }
                Publish(jpeg,time,pass);
            } catch(Exception ex) {Fail(-1,ex.Message);return;}
        }
    }

    // A device JPEG is used as is when it already is 640x480; otherwise decoded, resized, re-encoded.
    internal static string FromJpeg(byte[] bytes,out bool passthrough) {
        passthrough=false;
        if(bytes.Length<4 || bytes[0]!=0xFF || bytes[1]!=0xD8)return null;
        using(var ms=new MemoryStream(bytes))
        using(var img=Image.FromStream(ms)) {
            if(img.Width==Width && img.Height==Height) {passthrough=true;return System.Convert.ToBase64String(bytes);}
            return Encode(Resize(img));
        }
    }

    void Publish(string jpeg,long sampleTime,bool pass) {
        if(jpeg==null)return;
        var frame=new CameraFrame{Jpeg=jpeg,CapturedMs=Now(),Sequence=(int)Interlocked.Increment(ref frames),Width=Width,Height=Height,Passthrough=pass};
        lock(gate) {
            if(latest!=null && !latest.Consumed)dropped++;
            latest=frame;
        }
    }
    internal static long Now() {return (long)(DateTime.UtcNow-new DateTime(2026,1,1,0,0,0,DateTimeKind.Utc)).TotalMilliseconds;}

    void SyntheticLoop() {
        int seq=0;
        while(!stopping) {
            var rgb=new byte[Width*Height*3];int t=seq*fps;
            int bx=24+(t*7)%(Width-200),by=80+(t*3)%(Height-200);
            for(int y=0;y<Height;y++)for(int x=0;x<Width;x++) {
                int o=(y*Width+x)*3;bool box=x>=bx&&x<bx+160&&y>=by&&y<by+100;
                rgb[o]=(byte)(box?140:44);rgb[o+1]=(byte)(box?170:36);rgb[o+2]=(byte)(box?0:28);
            }
            string jpeg;
            if(syntheticRaw) {
                // exercise the raw paths: NV12 (via a 4:2:0 round trip), YUY2 and RGB32
                var nv12=YuvFromRgb(rgb);
                var converted=new byte[rgb.Length];
                ConvertNV12(nv12,Width,converted);RgbAssert(rgb,converted,24,"NV12");
                var yuy2=new byte[Width*Height*2];ConvertRGB(rgb,yuy2,"YUY2");var back=new byte[rgb.Length];ConvertYUY2(yuy2,Width*2,back);RgbAssert(rgb,back,24,"YUY2");
                jpeg=EncodeRgb(back);
            } else jpeg=EncodeRgb(rgb);
            Publish(jpeg,seq*10000000L/fps,false);seq++;
            Thread.Sleep(Math.Max(1,1000/fps));
        }
    }

    // The latest frame, or null when none arrived within maxAgeMs. Marks it consumed.
    internal CameraFrame Latest(long maxAgeMs) {
        lock(gate) {
            if(latest==null || Now()-latest.CapturedMs>maxAgeMs)return null;
            latest.Consumed=true;
            return latest;
        }
    }

    internal static Image Resize(Image img) {
        if(img.Width==Width && img.Height==Height)return img;
        var bmp=new Bitmap(Width,Height,PixelFormat.Format24bppRgb);
        using(var g=Graphics.FromImage(bmp)) {g.InterpolationMode=InterpolationMode.Bicubic;g.DrawImage(img,0,0,Width,Height);}
        img.Dispose();return bmp;
    }

    static ImageCodecInfo jpegCodec;
    internal static string Encode(Image img) {
        if(jpegCodec==null)foreach(var c in ImageCodecInfo.GetImageEncoders())if(c.FormatID==ImageFormat.Jpeg.Guid)jpegCodec=c;
        using(var p=new EncoderParameters(1))
        using(var ms=new MemoryStream()) {
            p.Param[0]=new EncoderParameter(Encoder.Quality,80L);
            img.Save(ms,jpegCodec,p);
            return System.Convert.ToBase64String(ms.ToArray());
        }
    }
    internal static string EncodeRgb(byte[] rgb) {
        var handle=GCHandle.Alloc(rgb,GCHandleType.Pinned);
        try {using(var bmp=new Bitmap(Width,Height,Width*3,PixelFormat.Format24bppRgb,handle.AddrOfPinnedObject()))return Encode(bmp);}
        finally {handle.Free();}
    }

    void Fail(int hr,string message) {
        if(stopping)return;
        error="摄像头中断"+(hr<0?"（0x"+hr.ToString("X8")+"）":"")+(message!=null?"："+message:"");
        Release();
        if(reopen++<5) {
            Thread.Sleep(1000*reopen);
            try {Start();error=null;} catch(Exception ex) {error=ex.Message;}
        } else error+="，请重新开始预览。";
    }

    void Release() {
        if(reader!=null){Marshal.ReleaseComObject(reader);reader=null;}
        if(source!=null){try{source.Shutdown();}catch{}if(activate!=null){try{activate.ShutdownObject(source);}catch{}}Marshal.ReleaseComObject(source);source=null;}
        if(activate!=null){Marshal.ReleaseComObject(activate);activate=null;}
    }

    public void Dispose() {
        stopping=true;
        var t=thread;
        if(t!=null && !synthetic && reader!=null)try{reader.Flush(MF.FIRST_VIDEO_STREAM);}catch{}
        if(t!=null)t.Join(3000);
        Release();
        lock(gate)latest=null;
        MF.Unref();
    }

    // ---- enumeration (no device started) ----
    internal static List<CameraDevice> List() {
        var result=new List<CameraDevice>();
        try {
            foreach(var pair in MF.Enumerate()) {Marshal.ReleaseComObject(pair.Item1);result.Add(pair.Item2);}
        } catch(Exception ex) {result.Add(new CameraDevice{Index=0,Name="（枚举失败："+ex.Message+"）"});}
        result.Add(new CameraDevice{Index=result.Count,Name="合成视频源（测试用，不打开摄像头）",Synthetic=true});
        return result;
    }

    // Formats of one device: this does activate the device briefly (the camera may light up), so it
    // is only called for the device the user selected.
    internal static List<string> Formats(CameraDevice device) {
        var list=new List<string>();
        if(device.Synthetic){list.Add("synthetic 640x480");return list;}
        foreach(var pair in MF.Enumerate()) {
            if(pair.Item2.Id!=device.Id){Marshal.ReleaseComObject(pair.Item1);continue;}
            IMFMediaSource src=null;IMFSourceReader reader=null;IMFAttributes attr=null;
            try {
                object obj;pair.Item1.ActivateObject(ref MF.IID_IMFMediaSource,out obj);src=(IMFMediaSource)obj;
                MF.MFCreateAttributes(out attr,1);attr.SetUINT32(ref MF.MF_SOURCE_READER_DISABLE_DXVA,1);
                IMFSourceReader r;MF.MFCreateSourceReaderFromMediaSource(src,attr,out r);reader=r;
                for(uint i=0;;i++) {
                    IMFMediaType t;int hr=reader.GetNativeMediaType(MF.FIRST_VIDEO_STREAM,i,out t);
                    if(hr!=0 || t==null)break;
                    Guid sub;t.GetGUID(ref MF.MF_MT_SUBTYPE,out sub);
                    string s=MF.Convertible(sub)?Describe(t):null;
                    Marshal.ReleaseComObject(t);
                    if(s!=null && !list.Contains(s))list.Add(s);
                }
            } catch(Exception ex) {list.Add("（读取格式失败："+ex.Message+"）");}
            finally {
                if(reader!=null)Marshal.ReleaseComObject(reader);
                if(attr!=null)Marshal.ReleaseComObject(attr);
                if(src!=null){try{src.Shutdown();}catch{}try{pair.Item1.ShutdownObject(src);}catch{}Marshal.ReleaseComObject(src);}
                Marshal.ReleaseComObject(pair.Item1);
            }
        }
        return list;
    }

    // ---- pixel conversions ----
    internal static unsafe void Convert(IntPtr data,int len,Guid sub,int stride,byte[] rgb) {
        if(sub==MF.MFVideoFormat_NV12) {
            if(len<Width*Height*3/2)throw new IOException("NV12 帧过短");
            ConvertNV12(data,stride,rgb);
        } else if(sub==MF.MFVideoFormat_YUY2) {
            if(len<Width*Height*2)throw new IOException("YUY2 帧过短");
            ConvertYUY2(data,stride*2,rgb);
        } else {
            if(len<Width*Height*4)throw new IOException("RGB32 帧过短");
            ConvertRGB32(data,stride*4,rgb);
        }
    }
    internal static unsafe void ConvertNV12(IntPtr data,int yStride,byte[] rgb) {
        byte* src=(byte*)data;int uvStride=yStride-(yStride&1);
        fixed(byte* dst=rgb)
            for(int y=0;y<Height;y++)for(int x=0;x<Width;x++) {
                int Y=src[y*yStride+x]-16,U=src[Height*yStride+(y>>1)*uvStride+(x&~1)]-128,V=src[Height*yStride+(y>>1)*uvStride+(x&~1)+1]-128;
                Put(dst,y,x,Y,U,V);
            }
    }
    internal static unsafe void ConvertNV12(byte[] nv12,int yStride,byte[] rgb) {
        fixed(byte* src=nv12,dst=rgb) {
            int uvStride=yStride-(yStride&1);
            for(int y=0;y<Height;y++)for(int x=0;x<Width;x++) {
                int Y=src[y*yStride+x]-16,U=src[Height*yStride+(y>>1)*uvStride+(x&~1)]-128,V=src[Height*yStride+(y>>1)*uvStride+(x&~1)+1]-128;
                Put(dst,y,x,Y,U,V);
            }
        }
    }
    internal static unsafe void ConvertYUY2(IntPtr data,int stride,byte[] rgb) {
        byte* src=(byte*)data;
        fixed(byte* dst=rgb)
            for(int y=0;y<Height;y++)for(int x=0;x<Width;x+=2) {
                int o=y*stride+x*2,U=src[o+1]-128,V=src[o+3]-128;
                Put(dst,y,x,src[o]-16,U,V);Put(dst,y,x+1,src[o+2]-16,U,V);
            }
    }
    internal static unsafe void ConvertYUY2(byte[] src,int stride,byte[] rgb) {
        fixed(byte* s=src,dst=rgb)
            for(int y=0;y<Height;y++)for(int x=0;x<Width;x+=2) {
                int o=y*stride+x*2,U=s[o+1]-128,V=s[o+3]-128;
                Put(dst,y,x,s[o]-16,U,V);Put(dst,y,x+1,s[o+2]-16,U,V);
            }
    }
    internal static unsafe void ConvertRGB32(IntPtr data,int stride,byte[] rgb) {
        byte* src=(byte*)data;
        fixed(byte* dst=rgb)
            for(int y=0;y<Height;y++)for(int x=0;x<Width;x++) {
                int s=y*stride+x*4,o=(y*Width+x)*3;dst[o]=src[s];dst[o+1]=src[s+1];dst[o+2]=src[s+2];
            }
    }
    static unsafe void Put(byte* dst,int y,int x,int Y,int U,int V) {
        int r=(298*Y+409*V+128)>>8,g=(298*Y-100*U-208*V+128)>>8,b=(298*Y+516*U+128)>>8,o=(y*Width+x)*3;
        dst[o]=(byte)(b<0?0:b>255?255:b);dst[o+1]=(byte)(g<0?0:g>255?255:g);dst[o+2]=(byte)(r<0?0:r>255?255:r);
    }
    // BT.601 limited range, the inverse of Put(): good enough to exercise the converters in tests.
    internal static byte[] YuvFromRgb(byte[] rgb) {
        var nv12=new byte[Width*Height*3/2];
        for(int y=0;y<Height;y++)for(int x=0;x<Width;x++) {
            int o=(y*Width+x)*3,r=rgb[o],g=rgb[o+1],b=rgb[o+2];
            nv12[y*Width+x]=(byte)(((66*r+129*g+25*b+128)>>8)+16);
            if((y&1)==0 && (x&1)==0) {
                int i=Width*Height+(y>>1)*Width+x;
                nv12[i]=Clip((((-38*r-74*g+112*b+128)>>8)+128));
                nv12[i+1]=Clip((((112*r-94*g-18*b+128)>>8)+128));
            }
        }
        return nv12;
    }
    internal static unsafe void ConvertRGB(byte[] rgb,byte[] yuy2,string format) {
        fixed(byte* s=rgb,d=yuy2)
            for(int y=0;y<Height;y++)for(int x=0;x<Width;x+=2) {
                int o=(y*Width+x)*3,o2=o+3,i=y*Width*2+x*2;
                int r=s[o],g=s[o+1],b=s[o+2],r2=s[o2],g2=s[o2],b2=s[o2+2];
                d[i]=(byte)(((66*r+129*g+25*b+128)>>8)+16);d[i+2]=(byte)(((66*r2+129*g2+25*b2+128)>>8)+16);
                d[i+1]=Clip((((-38*r-74*g+112*b+128)>>8)+128));d[i+3]=Clip((((112*r-94*g-18*b+128)>>8)+128));
            }
    }
    static byte Clip(int v){return (byte)(v<0?0:v>255?255:v);}
    // 4:2:0 keeps one chroma per 2x2 block, so only blocks of (nearly) one colour can round-trip
    // exactly; the test compares those and ignores block edges.
    internal static void RgbAssert(byte[] a,byte[] b,int tolerance,string what) {
        int worst=0;
        for(int by=0;by<Height;by+=2)for(int bx=0;bx<Width;bx+=2) {
            int lo=255,hi=0;
            for(int y=by;y<by+2;y++)for(int x=bx;x<bx+2;x++)for(int c=0;c<3;c++){int v=a[(y*Width+x)*3+c];if(v<lo)lo=v;if(v>hi)hi=v;}
            if(hi-lo>8)continue;
            for(int y=by;y<by+2;y++)for(int x=bx;x<bx+2;x++)for(int c=0;c<3;c++){int o=(y*Width+x)*3,d=Math.Abs(a[o]-b[o]);if(d>worst)worst=d;}
        }
        if(worst>tolerance)throw new IOException(what+" 转换误差 "+worst+" > "+tolerance);
    }

    sealed class ComPtr : IDisposable {
        internal object Object;
        internal ComPtr(IntPtr p) {Object=Marshal.GetObjectForIUnknown(p);Marshal.Release(p);}
        internal ComPtr(object o) {Object=o;}
        public void Dispose() {if(Object!=null){Marshal.ReleaseComObject(Object);Object=null;}}
    }
}

// ---- Media Foundation interop: IIDs and vtable order from the Windows SDK ----
static class MF {
    internal const uint FIRST_VIDEO_STREAM=0xFFFFFFFC;
    internal const int READERF_ENDOFSTREAM=0x2,READERF_ERROR=0x1;
    internal static Guid IID_IMFMediaSource=new Guid("279a808d-aec7-40c8-9c6b-a6b492c78a66");
    internal static Guid MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE=new Guid("c9acf24b-1e87-4bc3-8730-906b2ba39f17");
    internal static Guid MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP=new Guid("8ac35830-a416-4f6d-9df2-6b0bd12c5365");
    internal static Guid MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME=new Guid("d85b2c41-5f1d-4d22-9468-d7262428d38c");
    internal static Guid MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK=new Guid("58f0aad8-22bf-4f8a-b3d1-d14030c7ddc4");
    internal static Guid MF_SOURCE_READER_DISABLE_DXVA=new Guid("d19c3247-88d7-417a-a1ac-d3ff9c0b8f21");
    internal static Guid MF_MT_SUBTYPE=new Guid("f7e34c9a-42e8-4714-b74b-6e32c21fafdf");
    internal static Guid MF_MT_FRAME_SIZE=new Guid("1652c33d-d6b2-4012-b834-5836124ebf9c");
    internal static Guid MF_MT_FRAME_RATE=new Guid("c459a2c8-8d2d-4ee6-a14c-4e26c51a52cb");
    internal static Guid MF_MT_DEFAULT_STRIDE=new Guid("e4b9e1e4-6f79-4c4e-b202-347a3aff5ede");
    internal static Guid MFVideoFormat_MJPG=new Guid("47504a4d-0000-0010-8000-00aa00389b71");
    internal static Guid MFVideoFormat_NV12=new Guid("3231564e-0000-0010-8000-00aa00389b71");
    internal static Guid MFVideoFormat_YUY2=new Guid("32595559-0000-0010-8000-00aa00389b71");
    internal static Guid MFVideoFormat_RGB32=new Guid("00000016-0000-0010-8000-00aa00389b71");
    internal static bool Convertible(Guid g) {return g==MFVideoFormat_MJPG||g==MFVideoFormat_NV12||g==MFVideoFormat_YUY2||g==MFVideoFormat_RGB32;}
    internal static string Name(Guid g) {
        if(g==MFVideoFormat_MJPG)return "MJPG";if(g==MFVideoFormat_NV12)return "NV12";if(g==MFVideoFormat_YUY2)return "YUY2";if(g==MFVideoFormat_RGB32)return "RGB32";
        return g.ToString().Substring(0,8);
    }
    static int users;
    [DllImport("mfplat.dll")]static extern int MFStartup(uint version,uint flags);
    [DllImport("mfplat.dll")]static extern int MFShutdown();
    [DllImport("mfplat.dll")]internal static extern int MFCreateAttributes(out IMFAttributes attrs,uint count);
    [DllImport("mfplat.dll")]internal static extern int MFEnumDeviceSources(IMFAttributes attrs,out IntPtr sources,out uint count);
    [DllImport("mfreadwrite.dll")]internal static extern int MFCreateSourceReaderFromMediaSource(IMFMediaSource source,IMFAttributes attrs,out IMFSourceReader reader);
    internal static void Ref(){if(Interlocked.Increment(ref users)==1)MFStartup(0x00020070,1);}   // MFSTARTUP_LITE: Source Reader only
    internal static void Unref(){if(Interlocked.Decrement(ref users)==0)MFShutdown();}

    // Device activates. MFEnumDeviceSources does not start any camera; each IMFActivate is returned
    // unreleased so the caller can either release it or ActivateObject it.
    internal static List<Tuple<IMFActivate,CameraDevice>> Enumerate() {
        var list=new List<Tuple<IMFActivate,CameraDevice>>();
        IMFAttributes attr;MFCreateAttributes(out attr,1);
        attr.SetGUID(ref MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,ref MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP);
        IntPtr array;uint count;
        Marshal.ThrowExceptionForHR(MFEnumDeviceSources(attr,out array,out count));
        Marshal.ReleaseComObject(attr);
        try {
            for(uint i=0;i<count;i++) {
                IntPtr p=Marshal.ReadIntPtr(array,(int)(i*IntPtr.Size));
                var act=(IMFActivate)Marshal.GetObjectForIUnknown(p);Marshal.Release(p);
                string name=null,id=null;IntPtr q;int n;
                if(act.GetAllocatedString(ref MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME,out q,out n)==0 && q!=IntPtr.Zero){name=Marshal.PtrToStringUni(q);Marshal.FreeCoTaskMem(q);}
                if(act.GetAllocatedString(ref MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK,out q,out n)==0 && q!=IntPtr.Zero){id=Marshal.PtrToStringUni(q);Marshal.FreeCoTaskMem(q);}
                list.Add(Tuple.Create(act,new CameraDevice{Index=list.Count,Name=name??("摄像头 "+list.Count),Id=id??name}));
            }
        } finally {Marshal.FreeCoTaskMem(array);}
        return list;
    }
}

[ComImport,Guid("2cd2d921-c447-44a7-a13c-4adabfc247e3"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMFAttributes {
    [PreserveSig] int GetItem(ref Guid key,IntPtr value);
    [PreserveSig] int GetItemType(ref Guid key,out int type);
    [PreserveSig] int CompareItem(ref Guid key,IntPtr value,out int match);
    [PreserveSig] int Compare(IMFAttributes that,out int result);
    [PreserveSig] int GetUINT32(ref Guid key,out int value);
    [PreserveSig] int GetUINT64(ref Guid key,out ulong value);
    [PreserveSig] int GetDouble(ref Guid key,out double value);
    [PreserveSig] int GetGUID(ref Guid key,out Guid value);
    [PreserveSig] int GetStringLength(ref Guid key,out int length);
    [PreserveSig] int GetString(ref Guid key,IntPtr value,int size,out int length);
    [PreserveSig] int GetAllocatedString(ref Guid key,out IntPtr value,out int length);
    [PreserveSig] int GetBlobSize(ref Guid key,out int size);
    [PreserveSig] int GetBlob(ref Guid key,IntPtr data,int size,out int read);
    [PreserveSig] int GetAllocatedBlob(ref Guid key,out IntPtr data,out int size);
    [PreserveSig] int GetUnknown(ref Guid key,ref Guid iid,out IntPtr unknown);
    [PreserveSig] int SetItem(ref Guid key,IntPtr value);
    [PreserveSig] int DeleteItem(ref Guid key);
    [PreserveSig] int DeleteAllItems();
    [PreserveSig] int SetUINT32(ref Guid key,int value);
    [PreserveSig] int SetUINT64(ref Guid key,ulong value);
    [PreserveSig] int SetDouble(ref Guid key,double value);
    [PreserveSig] int SetGUID(ref Guid key,ref Guid value);
    [PreserveSig] int SetString(ref Guid key,[MarshalAs(UnmanagedType.LPWStr)] string value);
    [PreserveSig] int SetBlob(ref Guid key,IntPtr data,int size);
    [PreserveSig] int SetUnknown(ref Guid key,IntPtr unknown);
    [PreserveSig] int LockStore();
    [PreserveSig] int UnlockStore();
    [PreserveSig] int GetCount(out int count);
    [PreserveSig] int GetItemByIndex(int index,out Guid key,IntPtr value);
    [PreserveSig] int CopyAllItems(IMFAttributes to);
}

[ComImport,Guid("7FEE9E9A-4A89-47a6-899C-B6A53A70FB67"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMFActivate : IMFAttributes {
    [PreserveSig] int ActivateObject(ref Guid iid,[MarshalAs(UnmanagedType.IUnknown)] out object obj);
    [PreserveSig] int ShutdownObject([MarshalAs(UnmanagedType.IUnknown)] object obj);
    [PreserveSig] int DetachObject([MarshalAs(UnmanagedType.IUnknown)] object obj);
}

[ComImport,Guid("279a808d-aec7-40c8-9c6b-a6b492c78a66"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMFMediaSource {
    // IMFMediaEventGenerator first (GetEvent, BeginGetEvent, EndGetEvent, QueueEvent), then IMFMediaSource
    [PreserveSig] int GetEvent(int flags,out IntPtr ev);
    [PreserveSig] int BeginGetEvent(IntPtr callback,IntPtr state);
    [PreserveSig] int EndGetEvent(IntPtr result,out IntPtr ev);
    [PreserveSig] int QueueEvent(int type,ref Guid extended,int status,IntPtr value);
    [PreserveSig] int GetCharacteristics(out int characteristics);
    [PreserveSig] int CreatePresentationDescriptor(out IntPtr descriptor);
    [PreserveSig] int Start(IntPtr descriptor,ref Guid timeFormat,IntPtr data);
    [PreserveSig] int Stop();
    [PreserveSig] int Pause();
    [PreserveSig] int Shutdown();
}

[ComImport,Guid("70ae66f2-c809-4e4f-8915-bdcb406b7993"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMFSourceReader {
    [PreserveSig] int GetStreamSelection(uint stream,out int selected);
    [PreserveSig] int SetStreamSelection(uint stream,int selected);
    [PreserveSig] int GetNativeMediaType(uint stream,uint index,out IMFMediaType type);
    [PreserveSig] int GetCurrentMediaType(uint stream,out IMFMediaType type);
    [PreserveSig] int SetCurrentMediaType(uint stream,IntPtr reserved,IMFMediaType type);
    [PreserveSig] int SetCurrentPosition(ref Guid timeFormat,IntPtr position);
    [PreserveSig] int ReadSample(uint stream,int controlFlags,IntPtr actualStreamIndex,out int streamFlags,out long sampleTime,out IntPtr sample);
    [PreserveSig] int Flush(uint stream);
    [PreserveSig] int GetServiceForStream(uint stream,ref Guid service,ref Guid iid,out IntPtr serviceObject);
    [PreserveSig] int GetPresentationAttribute(uint stream,ref Guid attribute,out IntPtr value);
}

[ComImport,Guid("44ae0fa8-ea31-4109-8d2e-4cae4997c555"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMFMediaType : IMFAttributes {
    [PreserveSig] int GetMajorType(out Guid type);
    [PreserveSig] int IsCompressedFormat(out int compressed);
    [PreserveSig] int IsEqual(IMFMediaType that,out int flags);
    [PreserveSig] int GetRepresentation(ref Guid guid,out IntPtr representation);
    [PreserveSig] int FreeRepresentation(ref Guid guid,IntPtr representation);
}

[ComImport,Guid("c40a00f2-b93a-4d80-ae8c-5a1c634b58e4"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMFSample : IMFAttributes {
    [PreserveSig] int GetSampleFlags(out int flags);
    [PreserveSig] int SetSampleFlags(int flags);
    [PreserveSig] int GetSampleTime(out long time);
    [PreserveSig] int SetSampleTime(long time);
    [PreserveSig] int GetSampleDuration(out long duration);
    [PreserveSig] int SetSampleDuration(long duration);
    [PreserveSig] int GetBufferCount(out int count);
    [PreserveSig] int GetBufferByIndex(int index,out IntPtr buffer);
    [PreserveSig] int ConvertToContiguousBuffer(out IMFMediaBuffer buffer);
    [PreserveSig] int AddBuffer(IMFMediaBuffer buffer);
    [PreserveSig] int RemoveBufferByIndex(int index);
    [PreserveSig] int RemoveAllBuffers();
    [PreserveSig] int GetTotalLength(out int length);
    [PreserveSig] int CopyToBuffer(IMFMediaBuffer buffer);
}

[ComImport,Guid("045FA593-8799-42b8-BC8D-8968C6453507"),InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMFMediaBuffer {
    [PreserveSig] int Lock(out IntPtr data,out uint maxLength,out uint currentLength);
    [PreserveSig] int Unlock();
    [PreserveSig] int GetCurrentLength(out int length);
    [PreserveSig] int SetCurrentLength(int length);
    [PreserveSig] int GetMaxLength(out int length);
}
}
