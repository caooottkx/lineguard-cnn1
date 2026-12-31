"""Build offline CNN comparison viewer."""

import json

import numpy as np

from .paths import DOCS
from .run import CNN, MODELS, OUT, cases, load, prepare

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LineGuard · 手写数字识别</title>
<style>
*{box-sizing:border-box}body{background:#f4f5ef;color:#163533;margin:0;font:16px/1.65 system-ui}
main{margin:5vh auto;padding:0 4%;max-width:1030px}header{color:#116e65;font-weight:700;letter-spacing:2px}
h1{font-size:clamp(24px,4vw,40px);margin:12px 0}p,footer{color:#536762}section,nav{display:flex;gap:14px;flex-wrap:wrap}
article{background:white;border-radius:16px;padding:20px;flex:1;min-width:180px}canvas{width:100%;image-rendering:pixelated;border-radius:5px;display:block;margin:14px 0}
b{font-size:21px}button,select{padding:10px 16px;background:#155b53;color:white;border:0;border-radius:8px;font-size:15px;cursor:pointer}
nav{align-items:center;margin:24px 0}select{background:white;color:#153a35}footer{margin-top:24px;font-size:14px}
</style><main><header>LINEGUARD CNN　/　UCI OPTDIGITS</header>
<h1>缺了两行，还能认出这个数字吗？</h1>
<p>测试图像的第 3、4 行被从 4 到 11 的渐变灰度覆盖。右图用青色标出检测到的区域。网络将该区域置为中灰，并通过第二个通道读取掩膜。</p>
<nav><select id="mode" aria-label="筛选样例"><option>纠正了错误</option><option>引入了错误</option><option>两者都错</option><option>全部样本</option></select>
<button id="back">上一张</button><button id="next">下一张</button><span id="counter"></span></nav>
<section><article>原始图像<canvas></canvas><b></b></article><article>受损图像 · 增强 CNN<canvas></canvas><b></b></article><article>检测掩膜 · 完整 CNN<canvas></canvas><b></b></article></section>
<footer>这里展示固定位置的 1,797 张测试图像。本页读取种子 11 的预测。报告中的渐变带准确率为 91.56%，涵盖 5 个种子和 14 个位置。数据来自 UCI Optical Recognition of Handwritten Digits，E. Alpaydin 与 C. Kaynak，CC BY 4.0。受损图和掩膜由本项目生成。</footer></main>
<script>
const data=PAYLOAD, get=id=>document.getElementById(id)
let pool=[], at=0
function render(){
 const i=pool[at], [truth,base,ours,x,q,w]=data[i]
 get('counter').textContent=(at+1)+' / '+pool.length+'　测试集索引 '+i
 document.querySelectorAll('canvas').forEach((c,j)=>{
   c.width=c.height=8
   let ctx=c.getContext('2d')
   for(let k=0;k<64;k++){
     let v=Math.round((j? q:x)[k]*255/16)
     ctx.fillStyle=j===2&&!w[k]?'#12aa9b':'rgb('+[v,v,v].join(',')+')'
     ctx.fillRect(k%8,Math.floor(k/8),1,1)
   }
   let val=[truth,base,ours][j], b=c.nextElementSibling
   b.textContent=(j?'预测 ':'标签 ')+val+(j?(val===truth?'　正确':'　错误'):'')
   b.style.color=val===truth?'#145d54':'#b44024'
 })
}
get('mode').onchange=()=>{
 pool=data.map((_,i)=>i).filter(i=>{
 const [t,b,o]=data[i]
 return [b!==t&&o===t,b===t&&o!==t,b!==t&&o!==t,true][get('mode').selectedIndex]})
 at=0
 render()
}
get('back').onclick=()=>{at=(at+pool.length-1)%pool.length;render()}
get('next').onclick=()=>{at=(at+1)%pool.length;render()}
get('mode').onchange()
</script></html>"""


def main():
    x, y = load("tes")
    data = np.load(OUT / "predictions.npz")
    (index,) = np.where((data["specs"] == ["gradient", "H", "2"]).all(1))[0]
    q = list(cases(x))[index][3]
    w = 1 - prepare(q, "full")[..., 1]
    p = data["pred"][0, :, index]
    for j in [1, 4]:
        name = str(data["modes"][j])
        net = CNN.load(MODELS / f"{name}_11.npz")
        assert np.array_equal(net.forward(prepare(q, name)).argmax(1), p[j])
    rows = [
        [
            int(y[i]),
            int(p[1, i]),
            int(p[4, i]),
            *[a[i].ravel().astype(int).tolist() for a in (x, q, w)],
        ]
        for i in range(len(y))
    ]

    (DOCS / "demo.html").write_text(
        PAGE.replace("PAYLOAD", json.dumps(rows, separators=(",", ":"))), encoding="utf8"
    )


if __name__ == "__main__":
    main()
