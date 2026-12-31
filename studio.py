"""One brief per work. Private production and promotion records never leave .local/."""
import argparse
from datetime import datetime, timedelta, timezone
from html import escape
import json
from pathlib import Path
import re
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
WORKS = ROOT / "works"
PRIVATE = ROOT / ".local" / "production"
CST = timezone(timedelta(hours=8))
START = datetime(2026,12,30,tzinfo=CST)
END = datetime(2027,1,26,tzinfo=CST)  # exclusive
RULES = "https://openbmb.cn/docs/community/minicpm-o-5-5-innovation-challenge"
FORM = "https://modelbest.feishu.cn/share/base/form/shrcnTV81z3IPUdwKlGdtgYAUcd"
TAG = "#MiniCPM创新传播赛"
PLATFORMS = {
    "小红书": ("xiaohongshu.com","xhslink.com"), "B站": ("bilibili.com","b23.tv"),
    "抖音": ("douyin.com",), "微信": ("weixin.qq.com","weixinbridge.com"),
    "X": ("x.com","twitter.com"), "YouTube": ("youtube.com","youtu.be")
}
THRESHOLDS = [(1000,500),(10000,2000),(100000,5000),(1000000,10000)]
FIELDS = ("title","hook","goal","tool","props","prompt","shots","checks","roles","caption","question","demo")


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def identify(wid):
    if not re.fullmatch(r"[0-9]{3}-[a-z][a-z0-9-]*",wid):
        raise ValueError("ID 示例 003-rehearsal")
    return wid


def new(wid,title):
    path=WORKS/identify(wid)/"brief.json"
    if path.exists() or any(WORKS.glob(wid[:3]+"-*")):
        raise ValueError("同编号已存在，原稿未动")
    brief={k:"" for k in FIELDS}
    brief.update(title=title,shots=[["0–3s","",""]],checks=[],demo=[])
    save(path,brief)
    return path


def local_record(wid):
    return PRIVATE/identify(wid)/"record.json"


def init_record(wid):
    path=local_record(wid)
    if not path.exists():
        save(path,{"runtime":"","observed":"","review_url":"","consent_checked":False,
                   "outcome":"unverified","posts":[],"promoted_url":"","submitted_at":"",
                   "approval":"pending","invited_first_confirmed":False,"actual_promotion_yuan":0,
                   "lesson":"","next_test":""})
    return path


def stamp(value):
    dt=datetime.fromisoformat(value.replace("Z","+00:00"))
    if dt.tzinfo is None:
        raise ValueError("请标明时区，例如 2027-01-03T19:00:00+08:00")
    return dt.astimezone(CST)


def natural(x):
    if type(x) is not int or x<0:
        raise ValueError("数据必须是非负整数")
    return x


def tier(n,invited=False):
    return max([300 if invited else 100]+[v for k,v in THRESHOLDS if n>=k])


def post_url(platform,url):
    parsed=urlparse(url)
    host=parsed.hostname or ""
    if (platform not in PLATFORMS or parsed.scheme!="https" or not parsed.path.strip("/")
        or parsed.username or parsed.password or not any(host==d or host.endswith("."+d) for d in PLATFORMS[platform])):
        raise ValueError("请填平台原帖 HTTPS 链接，并核对域名")
    return url


def ready(record):
    return (record.get("outcome") in ("success","failure") and record.get("consent_checked") is True
            and all(record.get(k,"").strip() for k in ("observed","runtime","review_url")))


def analyze(record,now=None):
    now=now or datetime.now(CST)
    submitted=stamp(record["submitted_at"]) if record["submitted_at"] else None
    if submitted and submitted>now:
        raise ValueError("实际投稿时间不能在未来")
    actual=natural(record["actual_promotion_yuan"])
    if actual>10000 or record["approval"] not in ("pending","approved","rejected"):
        raise ValueError("核对实际投流额和初审状态")
    if type(record["invited_first_confirmed"]) is not bool:
        raise ValueError("请用布尔值标记受邀资格")
    notes=[]
    seen=set()
    candidates=[]
    target=None
    for post in record["posts"]:
        url=post_url(post["platform"],post["url"])
        if url in seen:
            raise ValueError("同一原帖重复录入")
        seen.add(url)
        pub=stamp(post["published_at"])
        if pub>now:
            raise ValueError("原帖尚未发布")
        if not START<=pub<END:
            notes.append("有原帖超出活动时间")
        if submitted and (submitted<pub or submitted.date()!=pub.date()):
            notes.append(post["platform"]+" 发布与投稿时间不符，请人工核对")
        history=[]
        for row in post["snapshots"]:
            t=stamp(row["at"])
            if t<pub or t>now:
                raise ValueError("传播量采样时间异常")
            interactions=sum(natural(row.get(x,0)) for x in ("likes","comments","shares"))
            history.append((t,natural(row["views"]),interactions))
        history.sort()
        valid=[x for x in history if x[0]<END]
        if valid and START<=pub<END:
            candidates.append((*valid[-1][1:],post["platform"],url))
        if url==record["promoted_url"]:
            target=history[-1][1] if history else 0
            if not history:
                notes.append("指定原帖未采样，按初始档显示")
    if seen and target is None:
        raise ValueError("请指定一条已录入的投流原帖")
    if not seen and (submitted or record["promoted_url"] or actual):
        raise ValueError("缺少原帖记录")
    if submitted and not START<=submitted<END:
        notes.append("投稿超出截止时间")
    if seen and not submitted:
        notes.append("尚未提交问卷" if now<END else "投稿期已结束，缺少回执")
    if record["approval"]=="approved" and not submitted:
        raise ValueError("已过审但未记录投稿时间")
    if now>=END and not seen:
        notes.append("本次投稿期已结束")
    if seen and not ready(record):
        notes.append("缺实测记录或素材授权核对")
    approved=(record["approval"]=="approved" and target is not None)
    estimate=tier(target,record["invited_first_confirmed"]) if approved else None
    gap=next((k-target for k,v in THRESHOLDS if target is not None and k>target),None)
    top=max(candidates) if candidates else None
    if not ready(record):
        stage="待实测/审阅"
    else:
        stage="可备稿"
    if seen:
        stage="待投稿"
    if submitted:
        stage={"pending":"待初审","approved":"已过审","rejected":"未通过"}[record["approval"]]
    return dict(stage=stage,notes=notes,actual=actual,estimate=estimate,
                delta=max(0,estimate-actual) if approved else None,
                promoted_views=target,next_gap=gap,
                best=top[2]+" "+str(top[0]) if top else "无锁榜前快照")


def kit(wid):
    w=read(WORKS/identify(wid)/"brief.json")
    if not all(w.get(k) for k in FIELDS) or not all(len(s)==3 and all(s) for s in w["shots"]):
        raise ValueError("请先补齐 brief.json 和分镜")
    if not re.fullmatch("[a-z][a-z0-9_-]*",w["tool"]) or not (ROOT/"tools"/w["tool"]/"manifest.json").exists():
        raise ValueError("请先实现工具")
    path=init_record(wid)
    r=read(path)
    lines=["# "+w["title"],w["goal"],"## 今天要拍什么",w["hook"],w["props"],
           "## Windows Codex 任务",f"按 AGENTS.md 和 missions/02-shoot.md 执行 {wid}。保留真实失败。用分支和草稿 PR 交付。",
           "## 前台提示词",w["prompt"],"## 分镜和口播（AI 现场回答）"]
    lines += ["**"+s[0]+"**  "+s[1]+"  “"+s[2]+"”" for s in w["shots"]]
    lines+=["## 验收"]+["- [ ] "+s for s in w["checks"]]
    lines+=["## 拍后填写", "在同目录 record.json 填写实际运行方式、观察结果、证据引用和授权核对，再生成一次。"]
    if ready(r):
        lines+=["## 待本人审核的原帖文案",w["caption"],r["observed"],w["roles"],r["runtime"],w["question"]+" "+TAG,
                "## 投稿备忘",f"原帖公开后当日提交，指定一条投流原帖。[问卷]({FORM}) · [活动规则]({RULES})",
                "## 已记原帖"]+[p["platform"]+" "+p["url"] for p in r["posts"]]
    else:
        lines+=["**尚无完整实测和授权记录。以下为构思，不能作为完成声明。**",w["caption"]]
    out=path.with_name("kit.md")
    out.write_text("\n\n".join(lines)+"\n",encoding="utf-8")
    return out


def report():
    rows=[]
    used=set()
    total=0
    for p in sorted(WORKS.glob("*/brief.json")):
        wid=identify(p.parent.name)
        w=read(p)
        path=local_record(wid)
        if path.exists():
            r=read(path)
            for post in r["posts"]:
                if post["url"] in used:
                    raise ValueError("跨作品重复原帖 "+wid)
                used.add(post["url"])
            a=analyze(r)
            total+=a["actual"]
            values=[a["stage"],a["promoted_views"],a["next_gap"],a["estimate"],a["actual"],a["delta"],a["best"],
                    " · ".join(a["notes"]) or r["next_test"] or r["lesson"]]
        else:
            values=["构思",None,None,None,None,None,None,w["goal"]]
        cells=[wid,w["title"],*values]
        print(" | ".join(str(x) if x is not None else "—" for x in cells))
        rows.append("<tr>"+"".join("<td>"+escape(str(x) if x is not None else "—")+"</td>" for x in cells)+"</tr>")
    out=PRIVATE/"index.html"
    out.parent.mkdir(parents=True,exist_ok=True)
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>制作与投流</title><style>body{{margin:5vw;background:#f6f5ee;color:#152f28;font:16px/1.6 system-ui}}h1{{font-size:clamp(28px,4vw,48px);margin:0}}p{{max-width:70ch}}strong{{color:#196850}}div{{overflow:auto}}table{{border-collapse:collapse;font-size:15px;width:100%;background:white}}th,td{{padding:14px;text-align:left;border-bottom:1px solid #d5dad3;min-width:5em}}th{{background:#163d34;color:white}}td:nth-child(2),td:last-child{{min-width:12em}}a{{color:#116752}}</style>
<h1>制作与投流</h1><p>{len(rows)} 个选题　<strong>已记录实际投流 ¥{total}</strong>　北京时间 {datetime.now(CST):%Y-%m-%d %H:%M}</p>
<div><table><thead><tr><th>编号</th><th>作品</th><th>进度</th><th>投流帖传播量</th><th>距下一档</th><th>规则估算 ¥</th><th>实际 ¥</th><th>待核对差额 ¥</th><th>锁榜前最佳单帖</th><th>待办与复盘</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>估算只在记录初审通过后显示，金额为推广资源。最佳单帖取各帖锁榜前最后一次快照，不跨帖相加，非官方榜单。更新记录后重新生成本页。</p>
<p><a href="{RULES}">活动规则</a>　<a href="{FORM}">官方投稿入口</a></p></html>"""
    out.write_text(html,encoding="utf-8")
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="cmd",required=True)
    c=sub.add_parser("new")
    c.add_argument("id")
    c.add_argument("title")
    sub.add_parser("kit").add_argument("id")
    sub.add_parser("report")
    a=cli.parse_args()
    print(new(a.id,a.title) if a.cmd=="new" else kit(a.id) if a.cmd=="kit" else report())
