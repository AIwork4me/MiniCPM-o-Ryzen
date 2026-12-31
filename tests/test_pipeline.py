import copy
from datetime import datetime
import hashlib
from http.client import HTTPConnection
from http.server import HTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import panel
import ryzen
import studio as st

NOW=st.stamp("2027-01-28T15:00:00+08:00")
URL="https://www.xiaohongshu.com/explore/example"


def sample():
    return dict(observed="样例",runtime="教学",review_url="local",outcome="failure",consent_checked=True,
        posts=[dict(url=URL,platform="小红书",published_at="2027-01-01T10:00+08:00",snapshots=[
            dict(at="2027-01-25T23:59:59+08:00",views=999),
            dict(at="2027-01-26T00:00:00+08:00",views=1000)]),
            dict(url="https://x.com/demo/status/12345",platform="X",published_at="2027-01-01T11:00+08:00",
                 snapshots=[dict(at="2027-01-02T11:00+08:00",views=12000)])],
        promoted_url=URL,submitted_at="2027-01-01T11:30+08:00",approval="approved",
        invited_first_confirmed=True,actual_promotion_yuan=300)


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir=Path(tmp.name)
        edit=patch.object(st,"PRIVATE",self.dir)
        edit.start()
        self.addCleanup(edit.stop)

    def test_tiers(self):
        self.assertEqual([st.tier(v) for v in (0,999,1000,9999,10000,100000,1000000,2000000)],
                         [100,100,500,500,2000,5000,10000,10000])
        self.assertEqual(st.tier(999,True),300)

    def test_best_single_post_and_target(self):
        a=st.analyze(sample(),NOW)
        self.assertEqual((a["best"],a["estimate"],a["delta"],a["next_gap"]),("X 12000",500,200,9000))

    def test_cutoff(self):
        r=sample()
        r["posts"].pop()
        a=st.analyze(r,NOW)
        self.assertEqual(a["best"],"小红书 999")
        self.assertEqual(a["promoted_views"],1000)

    def test_midnight_and_utc(self):
        r=sample()
        r["submitted_at"]="2027-01-01T16:01:00Z"
        self.assertTrue(st.analyze(r,NOW)["notes"])
        r["submitted_at"]="2027-01-01T15:59:59Z"
        self.assertFalse(st.analyze(r,NOW)["notes"])

    def test_pending_never_credited(self):
        r=sample()
        r.update(approval="pending",submitted_at="",actual_promotion_yuan=0)
        a=st.analyze(r,NOW)
        self.assertIsNone(a["estimate"])
        self.assertTrue(a["notes"])

    def test_reject_bad_records(self):
        for k,v in [("promoted_url",""),("submitted_at","2027-01-01T12:00"),("actual_promotion_yuan",-1)]:
            r=sample()
            r[k]=v
            with self.assertRaises(ValueError):
                st.analyze(r,NOW)
        r=sample()
        r["posts"].append(r["posts"][0])
        with self.assertRaises(ValueError):
            st.analyze(r,NOW)
        with self.assertRaises(ValueError):
            st.post_url("X","https://x.com.example.org/test")

    def test_new_and_no_overwrite(self):
        with patch.object(st,"WORKS",self.dir):
            st.new("003-student","片名")
            for bad in ("003-student","003-bad","../etc","002-","bad"):
                with self.assertRaises(ValueError):
                    st.new(bad,"增补")

    def test_kit_discloses_failure(self):
        p=st.kit("001-backpack")
        self.assertNotIn(st.TAG,p.read_text(encoding="utf-8"))
        st.save(p.with_name("record.json"),sample())
        self.assertIn(st.TAG,st.kit("001-backpack").read_text(encoding="utf-8"))

    def test_update_conflict(self):
        item=panel.load_all()["works"][0]
        msg=dict(action="save",id=item["id"],original=item["record"],record=copy.deepcopy(item["record"]))
        msg["record"]["lesson"]="学到了什么"
        panel.update(msg)
        with self.assertRaises(ValueError):
            panel.update(msg)

    def test_panel_http(self):
        with HTTPServer(("127.0.0.1",0), panel.Handler) as srv:
            t=threading.Thread(target=srv.serve_forever,daemon=True)
            t.start()
            self.addCleanup(t.join,2)
            self.addCleanup(srv.shutdown)
            conn=HTTPConnection("127.0.0.1",srv.server_port,timeout=3)
            def request(method,path,headers={},data=None):
                conn.request(method,path,data,headers)
                r=conn.getresponse()
                status=r.status
                body=r.read()
                conn.close()
                return status,body
            self.assertIn("创意制作台".encode(),request("GET","/")[1])
            self.assertEqual(request("GET","/data",{"Host":"elsewhere.test"})[0],403)
            self.assertEqual(request("POST","/edit",{"Origin":"https://elsewhere.test"})[0],403)
            data=json.loads(request("GET","/data")[1])
            self.assertGreaterEqual(len(data["works"]),2)
            payload=json.dumps(dict(action="kit",id="002-speed"))
            status,body=request("POST","/edit",{"Origin":f"http://127.0.0.1:{srv.server_port}",
                "Content-Type":"application/json"},payload)
            self.assertEqual(status,200)
            self.assertIn("分镜",json.loads(body)["text"])
            srv.shutdown()

    def test_manifest(self):
        files=ryzen.LOCK["files"]
        self.assertEqual(len(set(x["path"] for x in files)),10)
        self.assertEqual(sum(f["size"] for f in files),24663487616)
        self.assertIn(ryzen.MODEL,[x["path"] for x in files])
        for item in files:
            self.assertRegex(item["sha256"],r"^[0-9a-f]{64}$")
            self.assertNotIn("..",Path(item["path"]).parts)

    def test_verifier(self):
        path=self.dir/"test.gguf"
        path.write_bytes(b"GGUFx")
        item={"size":5,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        self.assertTrue(ryzen.verify(path,item))
        path.write_bytes(b"GGUFy")
        self.assertFalse(ryzen.verify(path,item))

    def test_backends(self):
        self.assertIn("-DGPU_TARGETS=gfx1151",ryzen.flags("hip"))
        self.assertIn("-DGGML_VULKAN=ON",ryzen.flags("vulkan"))
        self.assertNotIn("-DGGML_HIP=ON",ryzen.flags("cpu"))
