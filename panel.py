"""Loopback-only production desk. No remote writes or account connections."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import studio as st

HOST="127.0.0.1"
PORT=8770


def load_all():
    works=[]
    for p in sorted(st.WORKS.glob("*/brief.json")):
        wid=st.identify(p.parent.name)
        brief=st.read(p)
        rec=st.read(st.init_record(wid))
        works.append(dict(id=wid,brief=brief,record=rec,summary=st.analyze(rec)))
    return dict(works=works,form=st.FORM,rules=st.RULES,platforms=list(st.PLATFORMS))


def update(msg):
    wid=st.identify(msg["id"])
    if msg["action"]=="new":
        title=msg["title"].strip()
        if not title or len(title)>120:
            raise ValueError("请填写 120 字内的片名")
        st.new(wid,title)
        return {"ok":True}
    if not (st.WORKS/wid/"brief.json").is_file():
        raise ValueError("找不到作品")
    path=st.init_record(wid)
    if msg["action"]=="kit":
        return {"text":st.kit(wid).read_text(encoding="utf-8")}
    if msg["action"]!="save" or msg.get("original")!=st.read(path):
        raise ValueError("本机记录已更改，请刷新页面核对，未覆盖原记录")
    r=msg["record"]
    if r["outcome"] not in ("unverified","success","failure"):
        raise ValueError("请核对实测状态")
    st.ready(r)
    result=st.analyze(r)
    for other in st.PRIVATE.glob("*/record.json"):
        if other!=path and {p["url"] for p in st.read(other)["posts"]}.intersection(p["url"] for p in r["posts"]):
            raise ValueError("该链接已登记在另一件作品中")
    tmp=path.with_suffix(".tmp")
    st.save(tmp,r)
    os.replace(tmp,path)
    return result


class Handler(BaseHTTPRequestHandler):
    def send(self,status,data,fmt="application/json"):
        body=data if isinstance(data,bytes) else json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",fmt+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Content-Security-Policy","default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def serve(self,write):
        host=f"{HOST}:{self.server.server_port}"
        if self.headers.get("Host")!=host or self.headers.get("Origin","http://"+host)!="http://"+host:
            return self.send(403,{})
        try:
            if not write:
                if self.path in ("/","/props"):
                    p=st.ROOT/"web"/("panel.html" if self.path=="/" else "props.html")
                    return self.send(200,p.read_bytes(),"text/html")
                if self.path=="/data":
                    return self.send(200,load_all())
            elif self.path=="/edit" and self.headers.get("Origin")=="http://"+host and self.headers.get("Content-Type")=="application/json":
                size=int(self.headers.get("Content-Length","0"))
                if not 0<size<=512000:
                    return self.send(413,{})
                return self.send(200,update(json.loads(self.rfile.read(size))))
        except (ValueError,TypeError,KeyError,OSError,AttributeError) as err:
            return self.send(400,{"error":str(err)})
        self.send(404,{})

    def do_GET(self):
        self.serve(False)

    def do_POST(self):
        self.serve(True)


if __name__=="__main__":
    with HTTPServer((HOST,PORT),Handler) as server:
        print(f"Ryzen Studio · http://{HOST}:{PORT}  (Ctrl+C to stop)",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
