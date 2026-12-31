"""将 CSV 生成无外部依赖的实验浏览页，解压后双击 index.html。"""

import csv
import json

from .paths import DOCS, OUT

NAMES = {
    "clean_cnn": "无增强 CNN",
    "aug": "恒定条带增强",
    "replace": "仅替换像素",
    "mask": "仅掩膜通道",
    "full": "完整 CNN",
    "rich_aug": "混合增强",
    "rich_full": "混合增强与完整模块",
    "range_only": "移除趋势检测并重训",
    "no_affine": "仅推理时关闭趋势检测",
    "rows": "仅行检测",
    "cols": "仅列检测",
    "no_pair": "取消相邻约束",
    "residual_only": "仅残差判据",
    "tau1": "残差阈值 1.0",
    "tau4": "残差阈值 4.0",
    "zero": "零值填补",
    "visible_mean": "可见像素均值",
    "local_mean": "局部均值填补",
    "median": "中值滤波",
    "square_aug": "方块增强",
    "pixel_aug": "逐像素增强",
    "oracle": "已知位置参照",
    "knn_plain": "普通最近邻",
    "knn_range": "极差最近邻",
    "knn_paired": "极差与相邻约束最近邻",
    "knn_trend": "趋势检测最近邻",
}
METRICS = {
    "damaged": "六类双线平均",
    "clean": "干净图",
    "H": "横向双线",
    "V": "纵向双线",
    "black": "黑色条带",
    "gray": "中灰条带",
    "white": "白色条带",
    "jitter": "随机灰带",
    "gradient": "渐变条带",
    "ramp_noise": "带噪渐变",
    "width1": "单线遮挡",
    "width3": "三线遮挡",
    "reverse": "反向渐变",
    "zigzag": "交替条带",
    "patch": "局部方块",
}


def read(file):
    with (OUT / file).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    rows = {r["model"]: r for r in read("comparison.csv")}
    assert set(rows) == set(NAMES)
    for r in read("stress.csv"):
        rows[r["model"]][r["condition"]] = r["mean_pct"]
    links = [
        ("report/LineGuardCNN-Report.pdf", "阅读报告 ↗"),
        ("demo.html", "逐张查看样例 ↗"),
        ("experiments.md", "复现说明 ↗"),
    ]
    links = "".join(f'<a href="{u}">{v}</a>' for u, v in links if (DOCS / u).exists())
    # Generate a self-contained page for a local checkout or static docs/ hosting.
    import base64

    encoded = base64.b64encode((OUT / "comparison.csv").read_bytes()).decode("ascii")
    links += f'<a download="comparison.csv" href="data:text/csv;base64,{encoded}">完整 CSV ↓</a>'
    data = json.dumps([rows, NAMES, METRICS], ensure_ascii=False).replace("<", r"\u003c")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>LineGuard CNN · 实验对照</title>
<style>
*{box-sizing:border-box} body{margin:0;background:#f5f6f3;color:#162e34;font:16px/1.65 system-ui,sans-serif}
main{margin:42px auto;max-width:1060px;padding:0 4%}h1{font-size:clamp(26px,4vw,38px);margin:12px 0 4px}
p,footer{color:#445e61;max-width:860px}header{letter-spacing:2px;font-size:14px;font-weight:700;color:#086559}
nav,.tools{display:flex;gap:15px 25px;flex-wrap:wrap;align-items:center}
nav{margin:22px 0;border-bottom:1px solid #bdcfc8;padding-bottom:22px}
a{color:#006556;text-underline-offset:5px}select{padding:9px 11px;border:1px solid #9eaead;border-radius:5px;font:inherit;color:#113a39;background:white}
.frame{overflow:auto;background:white;border-top:2px solid #163936}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:9px 14px;text-align:right;border-bottom:1px solid #e1e9e5}
th{background:#e8efea;font-size:14px}th:first-child,td:first-child{text-align:left}
strong{color:#006457}small{font-size:12px;color:#566b6e;display:block}tr.main{background:#e1f1ec}
.track{background:#e9edeb;height:7px;min-width:135px}.bar{height:100%;background:#608783}
.main .bar{background:#067866}footer,#note{font-size:14px}footer{margin:18px 0 45px}
@media(max-width:650px){main{margin:22px auto} td,th{padding:8px}td:nth-child(2),th:nth-child(2){display:none}}
</style><main><header>LINEGUARD CNN　/　UCI OPTDIGITS</header>
<h1>遮挡位置未知时，哪些方法有效？</h1>
<p>在六种双线遮挡下，完整 CNN 比相同增强的基线提高 <strong>2.84 个百分点</strong>。将检测规则接入最近邻后，准确率升至 <strong>94.25%</strong>。切换到单线或局部方块，可以看到相邻约束的局限。</p>
<nav>LINKS</nav><div class="tools"><label>测试条件　<select id="metric"></select></label>
<label>对照组　<select id="base"></select></label>
<label><input type="checkbox" id="known"> 显示已知位置参照</label></div>
<p id="note"></p><div class="frame"><table><thead><tr><th>方法与代码名</th><th>准确率（0–100%）</th>
<th>准确率</th><th>差值（百分点）</th><th>训练种子数</th></tr></thead><tbody id="body"></tbody></table></div>
<footer>每种 CNN 的结果为 5 个种子的均值。最近邻为确定性计算，表中以横线标识。已知位置参照组使用了生成器的真实掩膜，无法直接部署。仅推理时关闭趋势检测的配置复用完整模型权重。所有差值由未舍入结果计算。模拟遮挡来自同一组 1,797 张测试图，不能当作相互独立的样本。</footer></main>
<script>
const [rows,names,metrics]=DATA;
const el=id=>document.getElementById(id), m=el('metric'), b=el('base'), known=el('known');
const options=pairs=>pairs.map(([id,name])=>'<option value="'+id+'">'+name+'</option>').join('');
m.innerHTML=options(Object.entries(metrics));
function refresh(){
  const ids=Object.keys(names).filter(id=>rows[id][m.value]!==undefined && (known.checked||id!=='oracle'));
  const prev=b.value;
  b.innerHTML=options(ids.map(id=>[id,names[id]]));
  b.value=ids.includes(prev)?prev:'aug';
  const value=id=>Number(rows[id][m.value]);
  const ref=value(b.value);
  el('note').textContent='按准确率从高到低排列，共 '+ids.length+' 组。浅绿色行表示完整 CNN。'+(ids.length<10?' 此项仅评估了部分冻结权重的模型。':'');
  el('body').innerHTML=ids.sort((a,b)=>value(b)-value(a)).map(id=>{
    const x=value(id), d=x-ref;
    return '<tr class="'+(id==='full'?'main':'')+'"><td>'+names[id]+'<small>'+id+'</small></td><td><div class="track"><div class="bar" style="width:'+x+'%"></div></div></td><td>'+x.toFixed(2)+'%</td><td>'+(id===b.value?'对照':(d>=0?'+':'')+d.toFixed(2))+'</td><td>'+(rows[id].runs==='1'?'—':rows[id].runs)+'</td></tr>'
  }).join('')
}
m.onchange=b.onchange=known.onchange=refresh;
m.value='damaged';refresh();
</script></html>"""
    (DOCS / "index.html").write_text(
        page.replace("LINKS", links).replace("=DATA;", "=" + data + ";"), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
