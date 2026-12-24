"use strict";
const $ = id => document.getElementById(id);
const fmt = n => n.toLocaleString("zh-CN");
const runs = new Map();
const groups = new Map();
const palette = ["#277656","#336f9d","#b25d22","#825399","#88731a","#227d81","#a34259","#4c5689","#686342"];
let busy = false, activeConfig, directory, summaryVersion = 0;

function element(tag, text, parent) {
  const node = document.createElement(tag);
  if (text !== null) node.textContent = text;
  if (parent) parent.append(node);
  return node;
}
function num(parent, name, value, min, max) {
  const label = element("label", name, parent);
  const input = element("input", null, label);
  Object.assign(input, {type:"number", step:"any", value, required:true});
  if(min!==undefined) input.min=min;
  if (max !== undefined) input.max = max;
  return input;
}
function xyzInputs(parent, values) {
  return ["X 半范围","Y 半范围","Z 下限","Z 上限"].map((name,i) =>
    num(parent, name+"（m）",values[i],i<2 ? 0 : undefined));
}
const limits = xyzInputs($("limits"),[43.565,43.565,-2.123,2.123]);
const masks = [$("maskMin"),$("maskMax")];
function xyzValues(inputs) {
  const values = inputs.map(input => input.valueAsNumber);
  const [x,y,low,high] = values.map(Math.fround);
  if (![x,y,low,high].every(Number.isFinite) || x<=0 || y<=0 || low>=high)
    throw Error("X、Y 半范围须大于 0，Z 下限须小于上限");
  return values;
}
function configValues() {
  const mask = masks.map(input=>input.value==="" ? null : input.valueAsNumber);
  if (mask.every(v=>v!==null) && mask[0]>mask[1]) throw Error("GT 中心高度下限不能大于上限");
  return {xyz:xyzValues(limits),percent:$("percent").valueAsNumber,mask};
}
function changed() {
  if (!activeConfig) return false;
  try { return JSON.stringify(configValues())!==JSON.stringify(activeConfig); }
  catch { return true; }
}
function updatePreview() {
  const [x,y,low,high] = limits.map(input => input.valueAsNumber);
  const valid = x>0 && y>0 && low<high;
  $("boxPreview").style.visibility = valid ? "visible" : "hidden";
  $("fullSize").textContent = valid ? [2*x,2*y,high-low].map(v=>v.toLocaleString("zh-CN",{maximumSignificantDigits:10})).join(" × ") : "—";
  if (!valid) return;
  const min=Math.min(low,0), max=Math.max(high,0), mid=(min+max)/2;
  const scale = Math.min(80/(.8*x+.65*y),43/(.3*x+.42*y+(max-min)/2));
  $("boxOrigin").setAttribute("cy",50+scale*mid);
  const points = [];
  for (const dx of [-x,x]) for (const dy of [-y,y]) for (const dz of [low,high])
    points.push([90+scale*(.8*dx-.65*dy),50+scale*(.3*dx+.42*dy-dz+mid)]);
  const edges = [];
  for (let i=0;i<8;i++) for (const bit of [1,2,4]) {
    if (!(i & bit)) edges.push("M"+points[i].join(",")+"L"+points[i|bit].join(","));
  }
  $("boxEdges").setAttribute("d",edges.join(" "));
}
updatePreview();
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
function setChecks(box, items) {
  const count=items.filter(run=>run.check.checked).length;
  box.checked=!!count && count===items.length;
  box.indeterminate=count>0 && count<items.length;
}
function selectedRuns() {
  return [...runs.values()].filter(run=>run.check.checked);
}
function lock(on) {
  busy=on;
  $("source").disabled=$("settings").disabled=on;
  $("start").disabled=on || !selectedRuns().length;
}
function selection() {
  const selected=selectedRuns();
  const dirty=changed();
  setChecks($("all"),[...runs.values()]);
  $("all").disabled=!runs.size;
  for (const group of groups.values()) {
    setChecks(group.check, group.items);
    const pending=group.items.filter(r=>!r.result);
    group.state.textContent=pending.length ? pending.length+" 待分析" : group.items.length+" 航次";
    group.state.classList.toggle("warning",!!pending.length);
    for(const run of group.items) {
      run.note.textContent=run.state;
      run.note.classList.toggle("warning",!run.result);
    }
  }
  const pending=selected.filter(r=>!r.result);
  $("selected").textContent="已选 "+selected.length+" / "+runs.size+" 个航次";
  $("start").disabled=busy || !selected.length;
  $("start").textContent=dirty ? "应用参数并分析" : pending.length ? "分析待处理航次（"+pending.length+"）" : "检查更新";
  const note=$("pending");
  note.replaceChildren();
  if (!selected.length) {
    if (runs.size) note.textContent="请勾选要展示的地图或航次。";
  } else if (pending.length) {
    element("strong",pending.length+" 个航次待分析",note);
    for (const run of pending) element("div",run.name+" · "+(run.error||run.state),note);
  }
  if (dirty) element("div","参数已修改，当前结果仍使用上次分析参数。",note);
}
function addGroup(name) {
  const details=element("details",null,$("runs"));
  const head=element("summary",null,details);
  const label=element("label",null,head);
  const check=element("input",null,label); check.type="checkbox";
  const color=palette[groups.size%palette.length];
  element("i",null,label).style.background=color;
  element("span",name,label);
  const state=element("small",null,head);
  const only=element("button","仅看",head);
  only.setAttribute("aria-label","仅看 "+name);
  const group={items:[],check,state,color,details};
  groups.set(name,group);
  check.onchange=()=>{
    for(const r of group.items) r.check.checked=check.checked;
    render();
  };
  only.onclick=()=>{
    for(const r of runs.values()) r.check.checked=r.map===name;
    render();
  };
  return group;
}
function populate(data, preserve, keepInputs) {
  const previous=new Map([...runs].map(([id,r])=>[id,r.check.checked]));
  const allSelected=selectedRuns().length===runs.size;
  const open=new Set([...groups].filter(([,g])=>g.details.open).map(([name])=>name));
  directory=data.directory;
  $("directory").value=$("directory").title=directory;
  $("directory").scrollLeft=$("directory").scrollWidth;
  activeConfig=data.config;
  if (!keepInputs) {
    limits.forEach((input,i)=>input.value=activeConfig.xyz[i]);
    masks.forEach((input,i)=>input.value=activeConfig.mask[i]??"");
    $("percent").value=activeConfig.percent;
  }
  updatePreview();
  groups.clear(); runs.clear(); $("runs").replaceChildren();
  for(const run of data.runs) {
    runs.set(run.id,run);
    const group=groups.get(run.map) || addGroup(run.map);
    group.items.push(run);
    if (preserve && open.has(run.map)) group.details.open=true;
    const label=element("label",null,group.details);
    run.check=element("input",null,label);
    run.check.type="checkbox";
    run.check.checked=!preserve || (previous.get(run.id)??allSelected);
    run.check.onchange=()=>render();
    element("span",run.name.startsWith(run.map+"_")?run.name.slice(run.map.length+1):run.name,label);
    run.note=element("small",run.state,label);
  }
  $("status").textContent=runs.size ? "" : "此目录中未发现含录制数据的 run_编号 航次。";
  $("progressPanel").hidden=true;
}
async function scan(choose=false, apply=false) {
  if (busy) return;
  lock(true);
  $("status").textContent=choose ? "请选择本地文件夹…" : "正在检查航次和缓存…";
  try {
    let dir=$("directory").value.trim();
    if(choose) {
      dir=await (await post("/choose",{directory:dir})).json();
      if(!dir) { $("status").textContent=""; return; }
    }
    if(!dir) throw Error("请选择或输入数据目录");
    const same=dir===directory && !!activeConfig;
    const config=apply ? configValues() : same ? activeConfig : undefined;
    const data=await (await post("/scan",{directory:dir,config})).json();
    if(!data.config) throw Error("请用新版 dashboard/app.py 启动网页后再读取目录");
    populate(data,same,same && !apply);
    if(apply && selectedRuns().length) await analyze();
    else render();
  } catch(e) {
    $("status").textContent=e.message;
    $("progressPanel").hidden=true;
    render();
  } finally { lock(false); }
}
$("directory").oninput=()=>{
  $("directory").title=$("directory").value;
  runs.clear(); groups.clear(); $("runs").replaceChildren();
  $("progressPanel").hidden=true; $("status").textContent="";
  activeConfig=null; render();
};
$("directory").onkeydown=e=>{ if(e.key==="Enter") scan(); };
$("all").onchange=()=>{
  for(const run of runs.values()) run.check.checked=$("all").checked;
  render();
};
$("settings").oninput=()=>{updatePreview(); selection();};
$("scan").onclick=()=>scan();
$("browse").onclick=()=>scan(true);
$("analysisMode").addEventListener("click",()=>{
  if (!$("recordView").hidden && activeConfig) scan();
});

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
function chart(parent, bins, results, layers=[{name:"参与",color:"#277656",bins:bins[0]}]) {
  const counts = bins.flatMap(b=>Object.keys(b).map(Number));
  const extent = Math.max(2,...counts.map(Math.abs));
  const centers = [];
  for(let z=-extent;z<=extent;z+=2) centers.push(z);
  const rows = centers.map(z=>[z,bins[0][z]||0,bins[1][z]||0]);
  const max = Math.max(...rows.map(r=>r[1]+r[2]),1);
  const legend = element("div",null,parent); legend.className="chartLegend";
  element("strong","GT 中心高度分布",legend);
  for(const {name,color} of [...layers,{name:"屏蔽",color:"#edb5b5"}]) {
    const span=element("span",null,legend);
    const swatch=element("b",null,span); swatch.className="swatch";
    swatch.style.background=color; span.append(name);
  }
  const ns="http://www.w3.org/2000/svg";
  const plot=element("div",null,parent); plot.className="heightPlot";
  const svg = document.createElementNS(ns,"svg"); plot.append(svg);
  svg.setAttribute("viewBox","0 0 480 174"); svg.setAttribute("role","img");
  svg.setAttribute("tabindex","0");
  svg.setAttribute("aria-label","GT 中心高度分布，每柱 2 米。左右方向键查看各区间的框次和 Z 范围");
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
  const columns=rows.map(([z],i)=>{
    const x=55+i*width;
    const slot=shape("rect",{x,y:24,width,height:148,fill:"transparent"});
    slot.dataset.index=i;
    let y=bottom;
    for(const layer of [...layers,{name:"屏蔽",color:"#edb5b5",bins:bins[1]}]) {
      const count=layer.bins[z]||0;
      if(!count) continue;
      const height=114*count/max;
      y-=height;
      const bar=shape("rect",{x:x+width*.08,y,width:width*.84,height,fill:layer.color});
      bar.dataset.index=i;
      if(layer.name!=="参与" && layer.name!=="屏蔽") bar.dataset.part=`${layer.name} ${fmt(count)}`;
    }
    if(z===0 || i===0 || i===rows.length-1 || (rows.length<16 && (i-(rows.length-1)/2)%2===0))
      shape("text",{x:x+width/2,y:164,"text-anchor":"middle",class:z===0?"zero":""},z===0?"0 m":z);
    return slot;
  });
  const tip=element("div",null,plot); tip.className="heightTip"; tip.hidden=true;
  tip.setAttribute("role","status");
  const config=activeConfig;
  let current=-1, part="", ranges, loading=false, error="";
  function hide() {
    columns[current]?.classList.remove("highlight");
    current=-1; tip.hidden=true;
  }
  function describe() {
    if(current<0) return;
    const [z,used,masked]=rows[current];
    const limits=ranges?.[z];
    let bounds="Z 下限 — · 上限 —";
    if(used+masked) {
      if(!config.percent) bounds="Z 上下限不限";
      else if(limits) bounds=`Z 下限 ${limits[0].toFixed(3)} m · 上限 ${limits[1].toFixed(3)} m`;
      else bounds=error || (loading ? "正在计算 Z 范围…" : "Z 范围不可用");
    }
    tip.replaceChildren();
    element("strong",`[${z-1}, ${z+1}) m${part ? " · "+part : ""}`,tip);
    element("div",`参与 ${fmt(used)} · 屏蔽 ${fmt(masked)} · 覆盖率 ≥ ${config.percent}%`,tip);
    element("div",bounds,tip);
    tip.hidden=false;
    const center=(55+(current+.5)*width)/480*plot.clientWidth;
    tip.style.left=Math.max(0,Math.min(center-tip.offsetWidth/2,plot.clientWidth-tip.offsetWidth))+"px";
    const shift=Math.max(0,tip.offsetHeight+4-plot.getBoundingClientRect().top);
    tip.style.transform=`translateY(${shift}px)`;
  }
  function show(i, label="") {
    hide();
    current=i; part=label;
    columns[i].classList.add("highlight");
    if(!ranges && !loading && config.percent && rows[i][1]+rows[i][2]) {
      loading=true; error="";
      post("/height-ranges",{...config,runs:results.map(r=>r.name),stamps:results.map(r=>r.stamp)})
        .then(res=>res.json()).then(data=>{ranges=data;})
        .catch(e=>{error=e.message;})
        .finally(()=>{loading=false; describe();});
    }
    describe();
  }
  svg.onpointerover=e=>{
    const {index,part}=e.target.dataset;
    if(index===undefined) hide(); else show(Number(index),part);
  };
  svg.onpointerleave=hide;
  svg.onfocus=()=>{if(current<0) show(Math.floor(rows.length/2));};
  svg.onblur=hide;
  svg.onkeydown=e=>{
    if(e.key==="Escape") hide();
    if(e.key==="ArrowLeft" || e.key==="ArrowRight") {
      e.preventDefault();
      const index=current<0 ? Math.floor(rows.length/2) : current;
      show(Math.max(0,Math.min(rows.length-1,index+(e.key==="ArrowLeft"?-1:1))));
    }
  };
  const detail=element("details",null,parent);
  element("summary","查看各 2 m 区间的框次",detail);
  table(detail,["中心高度（m）",...layers.map(l=>l.name),"屏蔽"],rows.map(([z,,b])=>
    [`[${z-1}, ${z+1})`,...layers.map(l=>fmt(l.bins[z]||0)),fmt(b)]));
}
const sizes = value => value ? value.map(v=>v.toFixed(3)) : ["—","—","—","—"];
function recommendations(parent, rec, outside, percent, global=false) {
  const rows = [["中心点","center"],[`≥ ${percent}%`,"coverage"]].map(([label,key],i)=>
    [label,fmt(outside[i]),...sizes(rec[key])]);
  element("h4",(global?"汇总":"航次")+"筛选与推荐范围（m）",parent);
  const headers=["规则","排除框次","X ±","Y ±","Z 下限","Z 上限"];
  table(parent,headers,rows);
  parent.lastElementChild.classList.add("wideTable");
  table(parent,["规则",rows[0][0],rows[1][0]],headers.slice(1).map((title,i)=>
    [title,rows[0][i+1],rows[1][i+1]]));
  parent.lastElementChild.classList.add("compactTable");
  if(global) element("small",rec.center ? "覆盖率推荐按 1 mm 步长依次优化 X、Y、Z 下限和上限。" : "没有参与统计的标注框，无法计算推荐范围。",parent);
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
  element("h3",runs.get(row.name).name,head);
  element("span",`${fmt(row.frames)} 帧 · 参与 ${fmt(row.used)} 框次 · 屏蔽 ${fmt(row.masked)} 框次`,head);
  const two=element("div",null,article); two.className="two";
  chart(element("div",null,two),row.bins,[row]);
  recommendations(element("div",null,two),row.recommendation,row.outside,config.percent);
  playback(article,row,config);
}
function progress(percent,label) {
  $("progress").value=percent; $("pct").textContent=percent.toFixed(1)+"%"; $("stage").textContent=label;
}
function aggregate(selected) {
  const totals={frames:0,used:0,masked:0,outside:[0,0],bins:[{},{}]};
  const layers=new Map();
  for(const {map,result} of selected) {
    if(!layers.has(map)) layers.set(map,{name:map,color:groups.get(map).color,bins:{}});
    const layer=layers.get(map);
    for(const key of ["frames","used","masked"]) totals[key]+=result[key];
    result.bins.forEach((bins,i)=>{
      totals.outside[i]+=result.outside[i];
      for(const [z,n] of Object.entries(bins)) {
        totals.bins[i][z]=(totals.bins[i][z]||0)+n;
        if(!i) layer.bins[z]=(layer.bins[z]||0)+n;
      }
    });
  }
  return {totals,layers:[...layers.values()]};
}
function render(merging=true) {
  selection();
  const version=++summaryVersion;
  const selected=selectedRuns().filter(r=>r.result);
  const panel=$("global");
  panel.hidden=$("results").hidden=!selected.length;
  panel.replaceChildren(); $("reports").replaceChildren();
  $("snapshot").textContent="以雷达的地面垂足为原点";
  if(!selected.length) return;
  const {totals,layers}=aggregate(selected);
  const {xyz:[x,y,low,high],percent,mask:[min,max]}=activeConfig;
  const filter=min===null && max===null ? "GT 高度不限" : `GT 高度 ${min??"−∞"} 至 ${max??"+∞"} m`;
  $("snapshot").textContent=`X ±${x} · Y ±${y} · Z ${low} 至 ${high} m · 覆盖率 ≥ ${percent}% · ${filter}`;
  const head=element("div",null,panel); head.className="reportHead";
  element("h2",(layers.length===1 ? layers[0].name : layers.length+" 张地图")+" · "+selected.length+" 个航次",head);
  element("span",`${fmt(totals.frames)} 帧 · 参与 ${fmt(totals.used)} 框次 · 屏蔽 ${fmt(totals.masked)} 框次`,head);
  const two=element("div",null,panel); two.className="two";
  chart(element("div",null,two),totals.bins,selected.map(r=>r.result),layers);
  const summary=element("div",null,two);
  const show=rec=>{
    if(version!==summaryVersion) return;
    summary.replaceChildren();
    recommendations(summary,rec,totals.outside,percent,true);
  };
  if(selected.length===1) show(selected[0].result.recommendation);
  else if (!merging) summary.textContent="分析完成后更新合并推荐。";
  else {
    summary.textContent="正在合并推荐范围…";
    post("/summary",{...activeConfig,runs:selected.map(r=>r.id),stamps:selected.map(r=>r.result.stamp)})
      .then(res=>res.json()).then(show).catch(e=>{summary.textContent=e.message;});
  }
  for(const run of selected) runResult(run.result,activeConfig);
}
async function analyze() {
  const ids=selectedRuns().map(r=>r.id);
  render();
  $("progressPanel").hidden=false; progress(0,"正在准备");
  for await(const event of events("/analyze",{...activeConfig,directory,runs:ids})) {
    if(event.type==="error") throw Error(event.error);
    if(event.type==="progress") {
      let label=event.label;
      for(const [id,run] of runs) if(label.includes(id)) label=label.replace(id,run.name);
      progress(event.percent,label);
    } else if(event.type==="run" || event.type==="failed") {
      const run=runs.get(event.name);
      const updated=run.result?.stamp!==event.stamp || event.type==="failed";
      run.result=event.type==="run" ? event : null;
      run.error=event.error;
      run.state=run.result ? "已缓存" : "分析失败";
      if(updated) render(false);
    } else if(event.type==="done") {
      $("progressPanel").hidden=true;
      render();
      return;
    }
  }
  throw Error("分析连接中断，请重新分析");
}
$("analysisForm").onsubmit=e=>{e.preventDefault(); scan(false,true);};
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
