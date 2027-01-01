import base64
import os
import struct
import tempfile
import unittest
from pathlib import Path
import wave
import perf_ryzen as perf
import ryzen as r


class WindowsPerf(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_device_name_and_env_isolation(self):
        parent={"PATH":"other","OMNI_APM_CPU":"0","mtmd_backend_device":"wrong",
                "GGML_CUDA_DISABLE_GRAPHS":"0","Omni_BACKEND_DEVICE":"wrong"}
        baseline=perf.prepare_env(self.root,"base",None,parent)
        self.assertIn("OMNI_APM_CPU",parent)
        for key in ["OMNI_APM_CPU","GGML_CUDA_DISABLE_GRAPHS","Omni_BACKEND_DEVICE","mtmd_backend_device"]:
            self.assertNotIn(key,baseline)
        self.assertEqual(perf.prepare_env(self.root,"apm-device","HIP0",parent)["MTMD_BACKEND_DEVICE"],"HIP0")
        with self.assertRaises(ValueError):
            perf.prepare_env(self.root,"apm-device",None,parent)

    def test_device_library_env_from_sdk(self):
        bitcode=self.root/"lib"/"llvm"/"amdgcn"/"bitcode"
        self.assertNotIn("HIP_DEVICE_LIB_PATH",perf.prepare_env(self.root,"base",None,{}))
        bitcode.mkdir(parents=True)
        (bitcode/"oclc_abi_version_400.bc").touch()
        env=perf.prepare_env(self.root,"base",None,{})
        if os.name=="nt":
            self.assertEqual(env["HIP_DEVICE_LIB_PATH"],str(bitcode))
        else:
            self.assertNotIn("HIP_DEVICE_LIB_PATH",env)

    def test_compat_patch_is_shared_and_verified(self):
        engine=self.root/"engine"; perf_dir=self.root/"perf"
        (engine/"tools/omni").mkdir(parents=True); (engine/"src").mkdir(); perf_dir.mkdir()
        (engine/"tools/omni/audition.cpp").write_bytes(b"a\n"); (engine/"src/x.cpp").write_bytes(b"x\n")
        ident=["-c","user.name=t","-c","user.email=t@t"]
        r.run(["git","init","-q","-b","main"],engine); r.run(["git","config","core.autocrlf","false"],engine)
        r.run(["git",*ident,"add","."],engine); r.run(["git",*ident,"commit","-q","-m","init"],engine)
        saved=(perf.r.ENGINE,perf.r.LOCK,perf.PERF,perf.COMPAT,perf.r.ROOT)
        perf.r.ENGINE,perf.r.LOCK,perf.PERF,perf.COMPAT,perf.r.ROOT=engine,{"engine":r.git(engine,"rev-parse","HEAD")},perf_dir,self.root/"absent.patch",self.root
        try:
            self.assertEqual(perf.source("base"),(engine,None,None))  # without compat: stock behaviour
            compat=self.root/"compat.patch"
            compat.write_bytes(b"diff --git a/src/x.cpp b/src/x.cpp\n--- a/src/x.cpp\n+++ b/src/x.cpp\n@@ -1 +1,2 @@\n x\n+y\n")
            case=perf_dir/"apm-igpu.patch"  # source() reads experiment patches from <root>/perf/
            case.write_bytes(b"diff --git a/tools/omni/audition.cpp b/tools/omni/audition.cpp\n--- a/tools/omni/audition.cpp\n+++ b/tools/omni/audition.cpp\n@@ -1 +1,2 @@\n a\n+b\n")
            perf.COMPAT=compat
            src,patch,compat_sha=perf.source("base",create=True)
            self.assertEqual((patch,src.name),(None,"src-compat")); self.assertEqual(compat_sha,perf.sha(compat))
            src2,patch2,_=perf.source("apm-igpu",create=True)
            self.assertEqual((patch2,src2.name),(perf.sha(case),"src-apm-igpu"))
            self.assertEqual(r.git(src2,"diff","--numstat","HEAD"),
                             "1\t0\tsrc/x.cpp\n1\t0\ttools/omni/audition.cpp")
            self.assertEqual(r.git(engine,"status","--porcelain"),"")  # main engine never patched
            (src/"src/x.cpp").write_bytes(b"x\ny\nz\n")
            with self.assertRaises(ValueError):
                perf.source("base")
        finally:
            (perf.r.ENGINE,perf.r.LOCK,perf.PERF,perf.COMPAT,perf.r.ROOT)=saved

    def test_single_change(self):
        b=perf.prepare_env(self.root,"base",None,{})
        for case,key in [("apm-cpu","OMNI_APM_CPU"),("vision-cpu","OMNI_VISION_CPU"),
                         ("vision-fa-off","OMNI_O5_VPM_FLASH_ATTN"),("graphs-env-off","GGML_CUDA_DISABLE_GRAPHS")]:
            changed=perf.prepare_env(self.root,case,None,{})
            self.assertEqual(set(changed.items())-set(b.items()),{(key,"0" if case=="vision-fa-off" else "1")})
            self.assertEqual(perf.build_dir(case),perf.build_dir("base"))

    def test_independent_graph_build(self):
        for name in ("clang.exe","clang++.exe"):
            (self.root/"bin").mkdir(exist_ok=True)
            (self.root/"bin"/name).touch()
        b=perf.settings(self.root,"base")
        alt=perf.settings(self.root,"graphs-off")
        self.assertEqual(set(b)-set(alt),{"-DGGML_HIP_GRAPHS=ON"})
        self.assertEqual(set(alt)-set(b),{"-DGGML_HIP_GRAPHS=OFF"})
        self.assertIn("-DGPU_TARGETS=gfx1151",b)
        self.assertEqual(len({perf.build_dir(c) for c in ("base","graphs-off",*perf.PATCHED)}),2+len(perf.PATCHED))
        # G10a: same source as T03, one extra cmake option
        self.assertEqual(perf.patches("m02-t03-wmma"),perf.patches("m02-t03"))
        self.assertIn("-DGGML_HIP_ROCWMMA_FATTN=ON",set(perf.settings(self.root,"m02-t03-wmma"))-set(perf.settings(self.root,"m02-t03")))
        for case, rel in perf.PATCHED.items():
            self.assertEqual(perf.patches(case)[-1], perf.r.ROOT/"perf"/rel)

    def test_metrics_fix_is_the_same_edit_in_every_fixed_case(self):
        # T02/T03 composites = unfixed composite + the standalone fc_unit_index patch, byte for byte.
        fixed=perf.r.ROOT/"perf"/"m02"/"patches"
        edit=(fixed/"metrics-index.patch").read_bytes()
        self.assertEqual(edit.count(b"-            const int fc_unit_index = octx->fc_unit_index;"),1)
        self.assertEqual(edit.count(b"+                const int fc_unit_index = octx->fc_unit_index;"),1)
        for unfixed,name in ((perf.r.ROOT/"perf"/"e000"/"audio-6da8aec9.patch","apm-fix+metrics.patch"),
                             (fixed/"apm-fix+g01.patch","apm-fix+g01+metrics.patch")):
            body=(fixed/name).read_bytes()
            self.assertTrue(body.endswith(edit),name)
            self.assertEqual(body[:-len(edit)],unfixed.read_bytes(),name)
        self.assertEqual(perf.PATCHED["m02-t02"],"m02/patches/apm-fix+metrics.patch")
        self.assertEqual(perf.PATCHED["m02-t03"],"m02/patches/apm-fix+g01+metrics.patch")

    def make_wav(self,count=16000):
        with wave.open(str(self.root/"0000.wav"),"wb") as w:
            w.setparams((1,2,16000,0,"NONE","not compressed"))
            w.writeframes(struct.pack("<h",-16384)*count)

    def test_fixed_input_encoding(self):
        self.make_wav()
        (self.root/"0000.jpg").write_bytes(b"\xff\xd8fake\xff\xd9")
        frame,=perf.fixture(self.root)
        pcm=base64.b64decode(frame["audio"])
        self.assertEqual(len(pcm),64000)
        self.assertEqual(struct.unpack_from("<f",pcm)[0],-.5)
        self.assertEqual(len(frame["video_frames"]),1)

    def test_reject_incomplete(self):
        self.make_wav(12000)
        with self.assertRaises(ValueError):
            perf.fixture(self.root)
        (self.root/"0000.jpg").write_bytes(b"\xff\xd8fake\xff\xd9")
        with self.assertRaises(ValueError):
            perf.fixture(self.root)


class Comparison(unittest.TestCase):
    def pair(self):
        import perf_compare as pc
        tags={k:"match" for k in pc.FIXED}
        tags["binary"]="same"
        row={k:{"p50":30,"p95":50,"n":2} for k in pc.METRICS}
        row.update(signal_chunks=2,valid_acked=1,tool_calls=1,metrics=2,expected=2,issues=0,send_late_ms={"p95":3})
        return (dict(tags,case="base"),[row]),(dict(tags,case="apm-cpu"),[dict(row,commit_ms={"p50":25,"p95":40,"n":2})])

    def test_matched_comparison_and_coverage(self):
        import perf_compare as pc
        a,b=self.pair()
        self.assertEqual(pc.compare(a,b)["metrics"]["commit_ms"]["p95"]["median_saved_ms"],10)
        b[1][0]["commit_ms"]["n"]=1
        b[1][0]["valid_acked"]=0
        result=pc.compare(a,b)
        self.assertIsNone(result["metrics"]["commit_ms"]["p95"]["median_saved_ms"])
        self.assertIn("candidate[0]/tool_unconfirmed",result["flags"])

    def test_reject_different_inputs_or_binary(self):
        import perf_compare as pc
        for key in ["input_sha256","brief_sha256","binary"]:
            a,b=self.pair()
            b[0][key]="mismatch"
            with self.assertRaises(ValueError):
                pc.compare(a,b)

    def test_failed_or_missing_attempt_blocks_comparison(self):
        import perf_compare as pc
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            perf.write(folder/"identity.json",{"warmup":0,"repeats":1})
            for rows in ([],[{"completed":False}]):
                perf.write(folder/"summary.json",rows)
                with self.assertRaises(ValueError):
                    pc.read_run(folder)
