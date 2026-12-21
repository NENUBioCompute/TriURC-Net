"""Populate the fixed layout exported by workbook.mjs, without a Node dependency on Linux."""
from pathlib import Path
import argparse
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as ET
from tables import model

NS="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
ET.register_namespace("x",NS[1:-1])
LAYOUT=Path(__file__).with_name("layout.zip")

def refresh(folder, prepare=False):
    book=folder/"TriURC-Net.xlsx"
    tabs=model(folder)
    parts={f"xl/worksheets/sheet{i}.xml":tab for i,tab in enumerate(tabs,1)}
    source,dest=(book,LAYOUT) if prepare else (LAYOUT,book)
    temp=dest.with_suffix(".tmp")
    with ZipFile(source) as zin, ZipFile(temp,"w",ZIP_DEFLATED) as out:
        for path in zin.namelist():
            raw=zin.read(path)
            if path in parts:
                root=ET.fromstring(raw)
                tab=parts[path]
                cells={c.get("r"):c for c in root.iter(NS+"c")}
                assert cells["B3"].findtext(NS+"v")==tab["tab"]
                if not prepare:
                    cells["B2"].find(NS+"v").text=tab["title"]
                    cells["B5"].find(NS+"v").text=tab["note"]
                assert len(root.find(NS+"sheetData"))==6+len(tab["rows"]) or max(
                    int(r.get("r")) for r in root.iter(NS+"row"))==6+len(tab["rows"])
                for i,row in enumerate(tab["rows"],7):
                    for j,value in enumerate(row,66):
                        cell=cells[chr(j)+str(i)]
                        v=cell.find(NS+"v")
                        if prepare:
                            v.text=""
                        else:
                            cell.set("t","str" if isinstance(value,str) else "n")
                            v.text=str(value)
                raw=ET.tostring(root,encoding="utf-8",xml_declaration=True)
            out.writestr(path,raw)
    temp.replace(dest)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--prepare-layout",action="store_true")
    args=p.parse_args()
    refresh(args.folder,args.prepare_layout)
