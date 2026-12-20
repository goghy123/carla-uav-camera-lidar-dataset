"use strict";
const $ = id => document.getElementById(id);
const fmt = n => n.toLocaleString("zh-CN");
const halfDefaults = [43.565, 43.565, 2.123];
const runNames = new Map();
const shown = [];
let busy = false;

function element(tag, text, parent) {
  const node = document.createElement(tag);
  if (text !== null) node.textContent = text;
  if (parent) parent.append(node);
  return node;
}
function num(parent, name, value, min, max) {
  const label = element("label", name, parent);
  const input = element("input", null, label);
  Object.assign(input, {type:"number", step:"any", value, min, required:true});
  if (max !== undefined) input.max = max;
  return input;
}
function xyzInputs(parent, values) {
  return ["X","Y","Z"].map((axis,i) => num(parent, axis+" 半范围（m）",values[i],0));
}
const limits = xyzInputs($("limits"),halfDefaults);
function updatePreview() {
  const half = limits.map(input => input.valueAsNumber);
  const valid = half.every(v => Number.isFinite(v) && v > 0);
  $("boxPreview").style.visibility = valid ? "visible" : "hidden";
  $("fullSize").textContent = valid ? half.map(v => (2*v).toLocaleString("zh-CN",{maximumSignificantDigits:12})).join(" × ") : "—";
  if (!valid) return;
  const [x,y,z] = half.map(v=>v/Math.max(...half));
  const scale = Math.min(80/(.8*x+.65*y),43/(.3*x+.42*y+z));
  const points = [];
  for (const dx of [-x,x]) for (const dy of [-y,y]) for (const dz of [-z,z])
    points.push([90+scale*(.8*dx-.65*dy),50+scale*(.3*dx+.42*dy-dz)]);
  const edges = [];
  for (let i=0;i<8;i++) for (const bit of [1,2,4]) {
    if (!(i & bit)) edges.push("M"+points[i].join(",")+"L"+points[i|bit].join(","));
  }
  $("boxEdges").setAttribute("d",edges.join(" "));
}
$("limits").addEventListener("input",updatePreview);
updatePreview();
function xyzValues(inputs) {
  const values = inputs.map(input => input.valueAsNumber);
  if (!values.every(v => Number.isFinite(v) && v > 0)) throw Error("X、Y、Z 半范围必须大于 0");
  return values;
}
async function post(path, data) {
  const res = await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
  if (!res.ok) throw Error((await res.json()).error || res.statusText);
  return res;
}
async function* events(path,data) {
  const reader=(await post(path,data)).body.getReader(), decoder=new TextDecoder();
  let pending="";
  while (true) {
    const {done,value}=await reader.read();
    pending+=decoder.decode(value,{stream:!done});
    const lines=pending.split("\n"); pending=lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
    if (done) break;
  }
}
const checks = () => [...$("runs").querySelectorAll("input:checked")];
function selection() {
  const count = checks().length;
  $("selected").textContent = "已选 "+count+" / "+runNames.size;
  $("all").checked = !!count && count===runNames.size;
  $("all").indeterminate = count>0 && count<runNames.size;
  $("start").disabled = busy || !count;
}
function lock(on) {
  busy = on;
  $("source").disabled = $("settings").disabled = on;
  selection();
}
function resetResults() {
  $("results").hidden = $("global").hidden = $("progressPanel").hidden = true;
  $("toGlobal").hidden = true;
  $("reports").replaceChildren();
  shown.length = 0;
}
async function scan(choose=false) {
  lock(true);
  $("status").textContent = choose ? "请选择本地文件夹…" : "正在识别航次…";
  try {
    let dir = $("directory").value.trim();
    if (choose) {
      dir = await (await post("/choose",{directory:dir})).json();
      if (!dir) { $("status").textContent=""; return; }
    }
    if (!dir) throw Error("请选择或输入数据目录");
    const data = await (await post("/scan",{directory:dir})).json();
    $("directory").value = data.directory;
    $("directory").title = data.directory;
    $("directory").scrollLeft = $("directory").scrollWidth;
    runNames.clear();
    $("runs").replaceChildren();
    resetResults();
    for (const run of data.runs) {
      runNames.set(run.id,run.name);
      const label = element("label",null,$("runs"));
      const check = element("input",null,label);
      Object.assign(check,{type:"checkbox",value:run.id,checked:true});
      const parts = run.name.split("/");
      const number = parts.pop();
      element("span", parts.join("/") || number, label);
      if (parts.length) element("small", number, label);
    }
    $("status").textContent = data.runs.length ? "" : "此目录中未发现含录制数据的 run_编号 航次。";
  } catch(e) { $("status").textContent=e.message; }
  finally { lock(false); }
}
$("directory").oninput = () => {
  $("directory").title = $("directory").value;
  runNames.clear(); $("runs").replaceChildren(); resetResults(); selection();
};
$("directory").onkeydown = e => { if(e.key==="Enter") scan(); };
$("runs").onchange = selection;
$("all").onchange = () => {
  for(const input of $("runs").querySelectorAll("input")) input.checked=$("all").checked;
  selection();
};
$("scan").onclick = () => scan();
$("browse").onclick = () => scan(true);

function table(parent, headers, rows) {
  const wrap = element("div",null,parent); wrap.className="scroll";
  const tbl = element("table",null,wrap);
  const tr = tbl.createTHead().insertRow();
  headers.forEach(h => element("th",h,tr).scope="col");
  const body = tbl.createTBody();
  for(const row of rows) {
    const line = body.insertRow();
    row.forEach(value => element("td",String(value),line));
  }
}
function chart(parent, bins) {
  const counts = bins.flatMap(b=>Object.keys(b).map(Number));
  if (!counts.length) { element("p","本航次没有 GT 标注。",parent); return; }
  const extent = Math.max(2,...counts.map(Math.abs));
  const centers = [];
  for(let z=-extent;z<=extent;z+=2) centers.push(z);
  const rows = centers.map(z=>[z,bins[0][z]||0,bins[1][z]||0]);
  const max = Math.max(...rows.map(r=>r[1]+r[2]),1);
  const legend = element("div",null,parent); legend.className="chartLegend";
  element("strong","GT 中心高度分布",legend);
  for(const [cls,name] of [["","参与"],[" red","屏蔽"]]) {
    const span=element("span",null,legend);
    element("b",null,span).className="swatch"+cls; span.append(name);
  }
  const ns="http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns,"svg"); parent.append(svg);
  svg.setAttribute("viewBox","0 0 480 174"); svg.setAttribute("role","img");
  svg.setAttribute("aria-label","GT 中心高度分布，每柱 2 米，零米居中，精确框次见下方明细");
  function shape(tag,attrs,text) {
    const n=document.createElementNS(ns,tag);
    for(const [key,val] of Object.entries(attrs)) n.setAttribute(key,val);
    if(text!==undefined) n.textContent=text; svg.append(n); return n;
  }
  const width=410/rows.length, bottom=144;
  shape("text",{x:55,y:16},"框次");
  for(const fraction of [0,.5,1]) {
    const y=bottom-fraction*114;
    shape("line",{x1:55,x2:465,y1:y,y2:y,stroke:"#d7e0da"});
    shape("text",{x:48,y:y+4,"text-anchor":"end"},fmt(Math.round(max*fraction)));
  }
  rows.forEach(([z,used,masked],i)=>{
    const x=55+i*width, h=114*used/max, m=114*masked/max;
    for(const [y,height,fill] of [[bottom-h,h,"#277656"],[bottom-h-m,m,"#edb5b5"]]) {
      if(!height) continue;
      const bar=shape("rect",{x:x+width*.08,y,width:width*.84,height,fill});
      const title=document.createElementNS(ns,"title");
      title.textContent=`[${z-1}, ${z+1}) m · 参与 ${used} · 屏蔽 ${masked}`; bar.append(title);
    }
    if(z===0 || i===0 || i===rows.length-1 || (rows.length<16 && i%2===0))
      shape("text",{x:x+width/2,y:164,"text-anchor":"middle",class:z===0?"zero":""},z===0?"0 m":z);
  });
  const detail=element("details",null,parent);
  element("summary","查看各 2 m 区间的框次",detail);
  table(detail,["中心高度区间（m）","参与","屏蔽"],rows.map(([z,a,b])=>[`[${z-1}, ${z+1})`,fmt(a),fmt(b)]));
}
const sizes = value => value ? value.map(v=>v.toFixed(3)) : ["—","—","—"];
function recommendations(parent, rec, outside, percent) {
  const rows = [["中心点","center"],[`覆盖率 ≥ ${percent}%`,"coverage"]].map(([label,key],i)=>
    [label,...(outside?[fmt(outside[i])]:[]),...sizes(rec[key])]);
  if (outside) element("h4","筛选结果与推荐半范围（m）",parent);
  table(parent,["规则",...(outside?["排除框次"]:[]),"X ±","Y ±","Z ±"],rows);
}
function playback(parent, row, config) {
  const form=element("form",null,parent); form.className="play";
  const field=element("label","回放规则",form);
  const rule=element("select",null,field);
  rule.add(new Option("3D 覆盖率","coverage")); rule.add(new Option("旧规则 · 中心点","center"));
  const pct=num(form,"覆盖率（%）",config.percent,0,100);
  rule.onchange=()=>{pct.disabled=rule.value==="center";};
  const presetLabel=element("label","回放范围",form);
  const preset=element("select",null,presetLabel);
  preset.add(new Option("当前分析范围","current"));
  if(row.used) {
    preset.add(new Option("中心点推荐","center"));
    preset.add(new Option(config.percent+"% 覆盖率推荐","coverage"));
  }
  preset.add(new Option("自定义","manual"));
  const values=xyzInputs(form,config.xyz);
  values.forEach(input=>input.oninput=()=>{preset.value="manual";});
  preset.onchange=()=>{
    if(preset.value==="manual") return;
    const dims=preset.value==="current"?config.xyz:sizes(row.recommendation[preset.value]);
    values.forEach((input,i)=>{input.value=dims[i];});
    if(preset.value!=="current") {
      rule.value=preset.value;
      pct.value=config.percent;
      rule.onchange();
    }
  };
  const launch=element("button","回放点云",form); launch.type="submit";
  const info=element("span","",form); info.className="replayStatus"; info.setAttribute("role","status");
  form.onsubmit=async e=>{
    e.preventDefault(); launch.disabled=true;
    try {
      await post("/play",{runs:[row.name], xyz:xyzValues(values),mask:config.mask,
        percent:rule.value==="center"?config.percent:pct.valueAsNumber,rule:rule.value});
      info.textContent="已启动点云回放";
    } catch(err) { info.textContent=err.message; } finally { launch.disabled=false; }
  };
}
function runResult(row,config) {
  const article=element("article",null,$("reports")); article.className="report";
  const head=element("div",null,article); head.className="reportHead";
  element("h3",runNames.get(row.name),head);
  element("span",`${fmt(row.frames)} 帧 · 参与 ${fmt(row.used)} 框次 · 屏蔽 ${fmt(row.masked)} 框次`,head);
  const two=element("div",null,article); two.className="two";
  chart(element("div",null,two),row.bins);
  recommendations(element("div",null,two),row.recommendation,row.outside,config.percent);
  playback(article,row,config);
}
function progress(percent,label) {
  $("progress").value=percent; $("pct").textContent=percent.toFixed(1)+"%"; $("stage").textContent=label;
}
function display(event,config) {
  if(event.type==="error") throw Error(event.error);
  if(event.type==="progress") {
    let label=event.label;
    for(const [id,name] of runNames) if(label.includes(id)) label=label.replace(id,name);
    progress(event.percent,label);
  } else if(event.type==="run") {
    shown.push(event); runResult(event,config);
  } else if(event.type==="done") {
    const panel=$("global"); panel.hidden=false; panel.replaceChildren();
    $("toGlobal").hidden=false;
    element("h2","全局推荐半范围（m）",panel);
    element("p",event.used ? `合并 ${shown.length} 个航次的 ${fmt(event.used)} 个参与框次。覆盖率方案以 1 mm 为步长，依次最小化 X、Y、Z。` : "本次没有参与统计的标注框，无法计算推荐范围。",panel);
    recommendations(panel,event.recommendation,null,config.percent);
    progress(100,"分析完成");
  }
}
$("analysisForm").onsubmit=async e=>{
  e.preventDefault();
  try {
    const config={xyz:xyzValues(limits),percent:$("percent").valueAsNumber,mask:$("mask").valueAsNumber,
      runs:checks().map(n=>n.value)};
    lock(true); resetResults(); $("status").textContent="";
    $("results").hidden=$("progressPanel").hidden=false; progress(0,"正在准备");
    $("snapshot").textContent=`本次半范围 X / Y / Z ± ${config.xyz.join(" / ")} m · 覆盖率 ≥ ${config.percent}% · ${config.mask?"屏蔽 |Z| > "+config.mask+" m":"全量高度"} · 计数按框次`;
    for await (const event of events("/analyze",config)) display(event,config);
    if($("global").hidden) throw Error("分析连接中断，请重新分析");
  } catch(err) { $("status").textContent=err.message; $("stage").textContent="分析未完成"; }
  finally { lock(false); }
};
(async()=>{
  try {
    $("directory").value=await (await fetch("/default")).json();
    if($("directory").value) await scan(); else $("status").textContent="请选择数据目录。";
  } catch(e) { $("status").textContent="请通过 python app.py 启动本地分析网页。"; }
})();

function switchView(showMap) {
  $("datasetTab").setAttribute("aria-pressed", !showMap);
  $("mapTab").setAttribute("aria-pressed", showMap);
  $("datasetView").hidden = showMap;
  $("mapView").hidden = !showMap;
  if (showMap && !$("mapView").hasAttribute("src")) $("mapView").src = "/map";
  document.title = (showMap ? "地图展示" : $("recordView").hidden ? "数据集分析" : "数据集录制") + " · CARLA UAV";
}
$("datasetTab").onclick = () => switchView(false);
$("mapTab").onclick = () => switchView(true);
