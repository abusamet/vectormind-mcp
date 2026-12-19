# SPDX-License-Identifier: MIT
import argparse, json, tempfile, os
from .server import serve
from .tools import TOOLS, call
def main(argv=None):
    p=argparse.ArgumentParser(prog="vectormind-mcp",description="VectorMind MCP server + CLI")
    p.add_argument("--version",action="store_true"); sub=p.add_subparsers(dest="cmd")
    sub.add_parser("serve"); sub.add_parser("tools"); sub.add_parser("demo")
    c=sub.add_parser("call"); c.add_argument("name"); c.add_argument("--args",default="{}")
    a=p.parse_args(argv)
    if a.version: print("vectormind-mcp 0.1.0"); return
    if a.cmd=="tools":
        for n,(d,_,_) in TOOLS.items(): print(f"{n}: {d}")
    elif a.cmd=="call": print(json.dumps(call(a.name,json.loads(a.args)),ensure_ascii=False,indent=2))
    elif a.cmd=="demo":
        db=os.path.join(tempfile.mkdtemp(),"demo.db")
        call("memory_store",{"text":"Abu Samet sells Purbachal plots, booking Tk 1,00,000, up to 60 installments.","tags":["real-estate"],"db_path":db})
        call("memory_store",{"text":"True North Digital sells Netflix shared screen for Tk 280.","tags":["agency"],"db_path":db})
        print(json.dumps(call("memory_search",{"query":"plot booking installment price","db_path":db}),indent=2))
        print(json.dumps(call("memory_stats",{"db_path":db}),indent=2))
    else: serve()
if __name__=="__main__": main()
