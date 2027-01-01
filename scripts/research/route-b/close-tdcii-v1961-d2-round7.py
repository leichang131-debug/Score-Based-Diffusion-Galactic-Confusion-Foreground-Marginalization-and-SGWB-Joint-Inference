"""Reproduce the completed joint audit without opening physical streams."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

CFG = Path("configs/research/route-b/v1961-d2-round7")
SRC = Path("scripts/research/route-b")
RES = Path("results/research/route-b")
PINS = {
    "": "af19d7342cdf602a26038b8224b670024c6e99a3c6e4121b6be5c1747629c1a7",
    "d2": "febbb5c871c2aa675f622a749461d3a0a963cabef26608afc2e5c14f7fc59398",
    "d3": "6fc74cbf6dcd0e405e824e93dea1e297e103599aba037bc38f7cc77a6c25a14a",
    "cache": "9685f6a3d711034ec3a62e98e909d9ed46178a7f3d96f5ca6014b621e1d07b52",
}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def run(name,*args):
    return subprocess.check_output([sys.executable,"-B",str(SRC/name),*map(str,args)])


def audit(root):
    for key,expected in PINS.items():
        need(sha(CFG/key/"protocol.json")==expected,f"Protocol {key}")
    parent=read(CFG/"protocol.json")
    handoff=RES/"v195-step065a-a800-handoff/final/numerical-handoff.json"
    h=read(handoff)
    need(sha(handoff)==parent["inputs_sha256"][str(handoff)] and h["numerical_handoff_issued"]
         and not h["held"]["original_sha256_gate_passed"],"Handoff")
    scope=parent["restrictions"]
    d2,d3,cache=(root/x for x in ("d2","d3","cache"))
    d=read(d2/"decision.json")
    need(d["protocol"]==PINS["d2"] and d["held"]==scope,"D2 scope")
    for filename,hash_value in d["files"].items():
        need(sha(d2/filename)==hash_value,filename)
    lock=read(d2/"execution-lock.json")
    for filename,k in (("run-tdcii-v1961-d2-round7.py","runner"),("tdcii_v1961_d2_r7_gram.py","gram_module")):
        need(sha(SRC/filename)==lock[k],"R7 implementation drift")
    train=json.loads(run("verify-tdcii-v1961-d2-r7-selection.py",d2))
    eng=json.loads(run("verify-tdcii-v1961-d2-r7-engineering.py",d2))
    need(train==read(d2/"selection-audit.json") and eng==read(d2/"engineering-audit.json"),"D2 report")
    need(d["candidate_independently_confirmed"]==train["confirmation_passed"],"Confirmation")
    if train["development_updates"]:
        policy=read(d2/"fit-policy-audit.json")
        need(policy["implementation"]==sha(SRC/"audit-tdcii-v1961-d2-r7-policy.py")
             and policy["development_sha256"]==sha(d2/"development.json.gz")
             and policy["pass_count"]==len(policy["rows"])==90
             and policy["max_ratio_of_nonzero_or_cutoff_margin"]<1,"Synthetic fit policy")
    materials=read(d3/"decision.json")
    with TemporaryDirectory() as temp:
        temp=Path(temp)
        run("audit-tdcii-v1961-d2-round7-d3.py","--protocol",CFG/"d3/protocol.json",
            "--parent",CFG/"protocol.json","--coefficient-replay",d3/"coefficient-replay.json","--out",temp)
        for name in ("axis-bounds.csv","axis-receipts.json","isolation-audit.json","role-inventory.json","decision.json"):
            need(sha(temp/name)==sha(d3/name),f"D3 receipt {name}")
    c6=json.loads(run("verify-tdcii-v1961-r7-c6.py","--protocol",CFG/"cache/protocol.json",
                      "--parent",CFG/"protocol.json","--report",cache/"receipt.json",
                      "--implementation",SRC/"audit-tdcii-v1961-r7-c6.py"))
    need(c6==read(cache/"verification.json") and not c6["formal_c6_2a_issued"],"C6 receipt")
    gates=dict(zip(parent["d3_gates"],(h["numerical_handoff_issued"],train["confirmation_passed"],
                                     materials["final_axis_gate"],materials["final_isolation_gate"]),strict=True))
    return dict(schema="tdcii-v1961-d2-r7-closeout-v1",base=parent["base_git"],protocols=PINS,
                r7=dict(development_updates=train["development_updates"],locked=train["locked"],
                        confirmation_updates=train["confirmation_updates"],engineering=eng,
                        selection_audit_sha256=sha(d2/"selection-audit.json")),
                d3_materials=dict(verified_axes=materials["development_axes_certified"],
                                  open_pairs=materials["pairs"],cohort_cut_issued=materials["cohort_cut_issued"],
                                  receipt_sha256=sha(d3/"decision.json")),
                c6_2a=c6,d3=gates,may_start_d3=all(gates.values()), restrictions=scope)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    print(json.dumps(audit(cli.parse_args().directory),indent=2,allow_nan=False))
