"use strict";
const $ = id => document.getElementById(id);
const canvas = document.querySelector("canvas"), ctx = canvas.getContext("2d");
const styles = {
  flat:  ["平路", "#157769"],
  high:  ["高架", "#245ddb"],
  slope: ["斜坡", "#cf550c"],
  low:   ["下穿", "#8534b2"]
};
const kinds = Object.keys(styles);
let map, lines = true, zoom = 1, scale, x, y, width, height;
let selected = new Set(), customized = false;
let frame, drag, pin, cursor, copyTimer;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

let key, poll, pendingPlan=false;
const images=new Map();

async function post(path, data) {
  const response=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},
                                  body:JSON.stringify(data)});
  const result=await response.json();
  if (!response.ok) throw Error(result.error || response.statusText);
  return result;
}
function renderMessage(text) {
  $("render").hidden=!text;
  $("render").textContent=text;
}
async function checkImagery(start=false) {
  const current=map;
  try {
    const info=await post("/imagery",{id:current.imagery.id,start});
    if (map===current) updateImagery(info);
  } catch (e) {
    if (map===current) {
      pendingPlan=false;
      renderMessage(e.message);
    }
  }
}
function updateImagery(info) {
  clearTimeout(poll);
  key=info?.key;
  map.imagery=info;
  $("plan").disabled=!info?.available;
  $("plan").title=key ? "显示已缓存的 UE4 俯视图" :
    info?.available ? "首次生成将启动后台 UE4 渲染" : map.reason || info?.message;
  renderMessage(info?.message || map.reason);
  if (info?.busy) poll=setTimeout(()=>checkImagery(),2000);
  if (key && pendingPlan) {
    pendingPlan=false;
    setMode(false);
  }
  requestDraw();
}

// Use a small overview immediately, then fetch only visible higher-resolution tiles.
function drawImagery(l,b,r,a) {
  if (!key) return;
  const visibleImages=new Set();
  ctx.save();
  ctx.scale(1,-1);
  const {left,top,span:extent,grid}=map.imagery;
  ctx.imageSmoothingQuality="high";
  // One's TestMap ground ends inside the capture border.
  if (map.level==="/Game/Goghy/Maps/TestMap/TestMap" && extent===8192) {
    ctx.beginPath();
    ctx.rect(-4000,-4001,8000,8000);
    ctx.clip();
  }
  const pixels=scale*devicePixelRatio*extent;
  for (const n of new Set([1,4,grid])) {
    if ((n===4 && pixels<2048) || (n>4 && pixels<8192)) break;
    const span=extent/n;
    const index=v=>clamp(Math.floor(v/span),0,n-1);
    for (let i=index(l-left);i<=index(r-left);i++) {
      for (let j=index(top-a);j<=index(top-b);j++) {
        const name=n+"-"+i+"-"+j;
        visibleImages.add(name);
        let img=images.get(name);
        if (!img) {
          img=new Image();
          images.set(name,img);
          img.onload=requestDraw;
          img.onerror=()=>{
            if (images.get(name)!==img) return;
            $("render").hidden=false;
            $("render").textContent="俯视图块加载失败，请刷新";
          };
          img.src="/tiles/"+map.imagery.id+"/"+key+"/"+name+".jpg";
        }
        if (img.complete && img.naturalWidth)
          ctx.drawImage(img,left+i*span,-top+j*span,span,span);
      }
    }
  }
  ctx.restore();
  for (const name of images.keys()) if (!visibleImages.has(name)) images.delete(name);
}

function prepare(data) {
  let left=Infinity, right=-Infinity, bottom=Infinity, top=-Infinity;
  const km = {flat:0, high:0, slope:0, low:0};
  const tiles = [];
  for (const part of data.parts) {
    if (!part.junction) km[part.kind] += part.length/1000;
    // Keep each vertical curve continuous so the casing never cuts across a ramp.
    const tile = buildPaths(part,part.rows);
    tiles.push(tile);
    left=Math.min(left,tile.left); right=Math.max(right,tile.right);
    bottom=Math.min(bottom,tile.bottom); top=Math.max(top,tile.top);
  }
  tiles.sort((a,b)=>a.z-b.z);
  return {tiles,km,left,right,bottom,top,path:data.path,name:data.name,level:data.level,
          reason:data.reason,imagery:data.imagery};
}

// Each row holds reference X, Y, heading, Z, grade and lane edges from right to left.
function buildPaths(part,rows) {
  const centers=new Path2D();
  let left=Infinity, right=-Infinity, bottom=Infinity, top=-Infinity;
  const slices=rows.map(([u,v,h,z,grade,...edges])=>{
    const dx=-Math.sin(h), dy=Math.cos(h);
    const points=edges.map(t=>[u+dx*t,v+dy*t]);
    for (const [a,b] of points) {
      left=Math.min(left,a); right=Math.max(right,a);
      bottom=Math.min(bottom,b); top=Math.max(top,b);
    }
    return points;
  });
  const lanes=part.lanes;
  for (let i=0; i<lanes.length; i++) {
    if (lanes[i]!=="driving") continue;
    for (let j=0;j<slices.length;j++) {
      const [u,v]=slices[j][i], [a,b]=slices[j][i+1];
      if (j===0) {
        centers.moveTo((u+a)/2,(v+b)/2);
      } else {
        centers.lineTo((u+a)/2,(v+b)/2);
      }
    }
  }
  return {part, rows, left,right,bottom,top,centers,
          z:rows[Math.floor(rows.length/2)][3]};
}

function resize() {
  width=canvas.clientWidth; height=canvas.clientHeight;
  canvas.width=Math.round(width*devicePixelRatio);
  canvas.height=Math.round(height*devicePixelRatio);
  requestDraw();
}
function reset() {
  if (!map) return;
  zoom=1;
  x=(map.left+map.right)/2; y=(map.bottom+map.top)/2;
  requestDraw();
}
function layout() {
  const compact=matchMedia("(max-width:800px), (max-height:560px), (orientation:portrait)").matches;
  const margin=compact ? 0 : clamp(height+450-width,0,170);
  const available=Math.max(80,width-(compact?(width>800?64:24):340));
  const tall=compact && height>width+150;
  scale=zoom*Math.min(available/(map.right-map.left),
    Math.max(80,height-(tall?220:compact?94:58))/(map.top-map.bottom));
  return [width/2+margin/2, height/2+(tall?-34:compact?20:0)];
}
function world(px,py) {
  const [cx,cy]=layout();
  return [x+(px-cx)/scale, y-(py-cy)/scale];
}
function requestDraw() {
  $("tip").hidden=true;
  if (!frame) frame=requestAnimationFrame(draw);
}
function stroke(path,color,size) {
  ctx.strokeStyle=color;
  ctx.lineWidth=size/scale;
  ctx.stroke(path);
}
function visible(t,l,b,r,a,includeBase=false) {
  return (includeBase || selected.has(t.part.kind)) && t.right>=l && t.left<=r && t.top>=b && t.bottom<=a;
}
function draw() {
  frame=null;
  if (!map) return;
  const [cx,cy]=layout(), [l,b]=world(0,height), [r,a]=world(width,0);
  const marker=$("marker");
  marker.toggleAttribute("hidden",!pin);
  if (pin) {
    marker.style.left=(cx+(pin[0]-x)*scale)+"px";
    marker.style.top=(cy-(pin[1]-y)*scale)+"px";
  } else if (cursor) {
    showCoordinates(world(...cursor));
  }
  const ratio=devicePixelRatio;
  ctx.setTransform(1,0,0,1,0,0);
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.setTransform(scale*ratio,0,0,-scale*ratio,(cx-x*scale)*ratio,(cy+y*scale)*ratio);
  ctx.lineJoin="round"; ctx.lineCap="round";
  const order=10**Math.floor(Math.log10(60/scale));
  const unit=Number((([1,2,5].find(n=>n*order*scale>=60) || 10)*order).toPrecision(3));
  $("scale").style.width=unit*scale+"px";
  $("scale").textContent=unit>=1000 ? unit/1000+" km" : unit<1 ? Math.round(unit*100)+" cm" : unit+" m";
  if (!lines) drawImagery(l,b,r,a);
  if (!selected.size) return;
  if (!lines) {
    ctx.fillStyle="#fff9e970";
    ctx.fillRect(l,b,r-l,a-b);
  }
  const tiles=map.tiles.filter(t=>visible(t,l-40,b-40,r+40,a+40));
  // At city scale the casing is wider than many elevation segments.
  // Paint continuous lines directly so adjoining segments never erase each other.
  if (scale<.5) {
    for (const t of tiles) stroke(t.centers,styles[t.part.kind][1],lines ? 1.35 : 2.4);
    return;
  }
  // A common casing per level keeps adjoining junction paths continuous.
  for (let i=0; i<tiles.length;) {
    let end=i+1;
    while (end<tiles.length && Math.abs(tiles[end].z-tiles[i].z)<.1) end++;
    for (let j=i;j<end;j++) {
      const t=tiles[j];
      if (!lines || t.z>0.1) stroke(t.centers,lines?"#f3ead3":"#fff9e9",lines?3.8:5);
    }
    for (let j=i;j<end;j++) {
      const t=tiles[j], color=styles[t.part.kind][1];
      stroke(t.centers,color,lines?clamp(scale*1.5,1.15,2.2):2.8);
    }
    i=end;
  }
}

// Distance is measured to the road footprint. Never snap the reported XY to a lane.
function roadsAt([u,v],near,includeBase=false) {
  const hits=new Map();
  for (const t of map.tiles) {
    if (!visible(t,u-near,v-near,u+near,v+near,includeBase)) continue;
    for (let i=1;i<t.rows.length;i++) {
      const p=t.rows[i-1], q=t.rows[i], dx=q[0]-p[0], dy=q[1]-p[1];
      const f=clamp(((u-p[0])*dx+(v-p[1])*dy)/(dx*dx+dy*dy||1),0,1);
      const mix=k=>p[k]+f*(q[k]-p[k]);
      const h=Math.atan2(Math.sin(p[2])*(1-f)+Math.sin(q[2])*f,Math.cos(p[2])*(1-f)+Math.cos(q[2])*f);
      const offset=clamp((v-mix(1))*Math.cos(h)-(u-mix(0))*Math.sin(h),mix(5),mix(p.length-1));
      const d=Math.hypot(u-mix(0)+offset*Math.sin(h),v-mix(1)-offset*Math.cos(h));
      const {id,kind}=t.part;
      if (d>near || d>=(hits.get(id)?.d ?? Infinity)) continue;
      hits.set(id,{id,kind,d,z:mix(3),grade:mix(4)});
    }
  }
  return [...hits.values()].sort((a,b)=>Math.floor(a.d*10)-Math.floor(b.d*10) || b.z-a.z);
}
function inMap([u,v]) {
  if (!map) return false;
  const img=map.imagery;
  if (img) return u>=img.left && u<=img.left+img.span && v<=img.top && v>=img.top-img.span;
  return u>=map.left-50 && u<=map.right+50 && v>=map.bottom-50 && v<=map.top+50;
}
function numbers([u,v]) {
  const cm=n=>Math.round(n*100) || 0;
  return {x:cm(u),y:-cm(v)||0,ox:(cm(u)/100).toFixed(2),oy:(cm(v)/100).toFixed(2)};
}
function showCoordinates(point) {
  const p=point && inMap(point) ? numbers(point) : null;
  $("ueX").textContent="X "+(p?.x ?? "—");
  $("ueY").textContent="Y "+(p?.y ?? "—");
  $("odX").textContent="X "+(p?.ox ?? "—");
  $("odY").textContent="Y "+(p?.oy ?? "—");
}
function resetCopy() {
  clearTimeout(copyTimer);
  $("manual").hidden=true;
  $("copyLabel").textContent="复制位置";
}
function setPin(point,keepRoad=false) {
  if (point && !inMap(point)) return;
  pin=point;
  resetCopy();
  const road=$("road"), previous=road.value;
  road.replaceChildren();
  if (pin) {
    // A separate, sub-metre tolerance prevents overview hover distances from
    // assigning a distant road or a fictitious elevation to an off-road pin.
    // Keep point lookup available on the unannotated UE4 image.
    for (const hit of roadsAt(pin,.10,!lines && !selected.size)) {
      const label=styles[hit.kind][0]+" · 道路 "+hit.id+" · "+hit.z.toFixed(2)+" m";
      road.add(new Option(label,hit.id));
    }
    if (keepRoad && Array.from(road.options).some(o=>o.value===previous)) road.value=previous;
  }
  road.hidden=!road.options.length;
  $("guide").hidden=!road.hidden;
  $("guide").textContent=pin?"仅平面坐标":"点击地图固定坐标";
  $("positionMode").textContent=pin?"已固定":"指针位置";
  $("location").classList.toggle("pinned",!!pin);
  $("clear").disabled=$("copy").disabled=!pin;
  showCoordinates(pin);
  requestDraw();
}
$("road").onchange=resetCopy;
$("clear").onclick=()=>setPin(null);
$("copy").onclick=async()=>{
  if (!pin) return;
  const {x,y,ox,oy}=numbers(pin);
  const road=$("road").selectedOptions[0];
  const lines=[
    map.name+" "+(map.level || map.path),
    "UE4 世界坐标 (cm) X="+x+" Y="+y,
    "CARLA (m) X="+ox+" Y="+(y/100).toFixed(2),
    "OpenDRIVE (m) X="+ox+" Y="+oy
  ];
  if (road) lines.push("道路及参考高程："+road.text);
  const text=lines.join("\n");
  resetCopy();
  try {
    await navigator.clipboard.writeText(text);
    $("copyLabel").textContent="已复制";
    copyTimer=setTimeout(resetCopy,1800);
  } catch {
    const field=$("manual");
    field.value=text;
    field.hidden=false;
    field.select();
    $("copyLabel").textContent="手动复制";
  }
};
document.addEventListener("keydown",e=>{
  if (e.key==="Escape" && pin) setPin(null);
});
function inspect(px,py) {
  cursor=[px,py];
  const point=world(px,py);
  if (!pin) showCoordinates(point);
  const hit=roadsAt(point,6/scale)[0];
  const tip=$("tip");
  tip.hidden=!hit;
  if (hit) {
    tip.textContent=styles[hit.kind][0]+"   ·   道路 "+hit.id+"\n高程 "+hit.z.toFixed(2)+" m　纵坡 "+hit.grade.toFixed(2)+"%";
    tip.style.left=Math.max(0,Math.min(px+16,width-tip.offsetWidth-8))+"px";
    tip.style.top=(py+tip.offsetHeight+20>height ? py-tip.offsetHeight-12 : py+16)+"px";
  }
}
function magnify(factor,px,py) {
  if (!map) return;
  if (px===undefined) [px,py]=layout();
  const [u,v]=world(px,py);
  zoom=clamp(zoom*factor,.75,200);
  const [a,b]=world(px,py);
  x+=u-a; y+=v-b;
  requestDraw();
}
function updateFilters() {
  for (const button of $("filters").children) {
    const kind=button.dataset.kind, shown=selected.has(kind);
    button.setAttribute("aria-pressed",shown);
    button.title=(shown?"隐藏":"显示")+styles[kind][0];
  }
  if (pin) setPin(pin,true);
  else requestDraw();
}
function setFilters(values) {
  customized=true;
  selected=new Set(values);
  updateFilters();
}
function setMode(value) {
  lines=value;
  $("plan").setAttribute("aria-pressed",!lines);
  $("lines").setAttribute("aria-pressed",lines);
  // Start with a clean photo and a complete topology until the first user choice.
  if (!customized) selected=new Set(lines?kinds:[]);
  updateFilters();
}
for (const [kind,[name,color]] of Object.entries(styles)) {
  const button=document.createElement("button");
  button.dataset.kind=kind;
  button.style.setProperty("--color",color);
  button.innerHTML='<i aria-hidden="true"></i>'+name+"<small></small>";
  button.onclick=()=>{
    customized=true;
    if (selected.has(kind)) selected.delete(kind);
    else selected.add(kind);
    updateFilters();
  };
  $("filters").append(button);
}
$("all").onclick=()=>setFilters(kinds);
$("none").onclick=()=>setFilters([]);
$("plan").onclick=()=>{
  if (key) return setMode(false);
  pendingPlan=true;
  renderMessage("正在请求 UE4 俯视图…");
  checkImagery(true);
};
$("lines").onclick=()=>{
  pendingPlan=false;
  setMode(true);
};
$("plus").onclick=()=>magnify(1.6);
$("minus").onclick=()=>magnify(1/1.6);
$("fit").onclick=reset;
canvas.onwheel=e=>{
  if (e.ctrlKey) return;
  e.preventDefault();
  magnify(Math.exp(-clamp(e.deltaY,-200,200)*.0025),e.offsetX,e.offsetY);
};
canvas.onpointerdown=e=>{
  if (!map || !e.isPrimary || e.button!==0) return;
  canvas.setPointerCapture(e.pointerId);
  drag=[e.offsetX,e.offsetY,x,y];
};
canvas.onpointermove=e=>{
  if (!map || !e.isPrimary) return;
  if (!drag) return inspect(e.offsetX,e.offsetY);
  if (!drag.moved && Math.hypot(e.offsetX-drag[0],e.offsetY-drag[1])<4) return;
  drag.moved=true;
  cursor=[e.offsetX,e.offsetY];
  x=drag[2]-(e.offsetX-drag[0])/scale;
  y=drag[3]+(e.offsetY-drag[1])/scale;
  requestDraw();
};
canvas.onpointerup=e=>{
  if (drag && !drag.moved && e.isPrimary && Math.hypot(e.offsetX-drag[0],e.offsetY-drag[1])<4)
    setPin(world(e.offsetX,e.offsetY));
  if (e.isPrimary) drag=null;
};
canvas.onlostpointercapture=()=>{drag=null};
canvas.onpointerleave=()=>{
  cursor=null;
  $("tip").hidden=true;
  if (!pin) showCoordinates(null);
};
canvas.onkeydown=e=>{
  if (!map) return;
  switch (e.key) {
    case "Enter": setPin([x,y]); break;
    case "Home": reset(); break;
    case "+": case "=": magnify(1.6); break;
    case "-": magnify(1/1.6); break;
    case "ArrowUp": y+=60/scale; break;
    case "ArrowDown": y-=60/scale; break;
    case "ArrowLeft": x-=60/scale; break;
    case "ArrowRight": x+=60/scale; break;
    default: return;
  }
  e.preventDefault();
  requestDraw();
};

const sources=[null,null];
let editing=0;
const draft=["",""];
function editSource(index) {
  draft[editing]=$("mapPath").value;
  editing=index;
  $("official").setAttribute("aria-pressed",!index);
  $("custom").setAttribute("aria-pressed",!!index);
  $("browseFile").hidden=!index;
  $("restore").hidden=!!index;
  $("pathLabel").textContent=index ? "地图文件或文件夹" : "CARLA Content 目录";
  $("mapPath").placeholder=index ? "粘贴 .xodr、.umap 或地图文件夹路径" : "粘贴 CARLA 源码或 Content 路径";
  $("mapPath").value=draft[index];
  $("pathError").textContent="";
  $("mapPath").scrollLeft=$("mapPath").scrollWidth;
}
function openPaths(index) {
  for (const i of [0,1]) draft[i]=sources[i]?.root || "";
  $("mapPath").value=draft[editing];
  editSource(index);
  $("settings").showModal();
  $("mapPath").scrollLeft=$("mapPath").scrollWidth;
}
$("official").onclick=()=>editSource(0);
$("custom").onclick=()=>editSource(1);
$("paths").onclick=()=>openPaths(Number(!!sources[1]?.maps.some(m=>m.path===map?.path)));
$("cancel").onclick=()=>$("settings").close();
async function browse(kind) {
  try {
    const path=await post("/choose",{kind,directory:$("mapPath").value || sources[0]?.root || ""});
    if (path) {
      $("mapPath").value=path;
      $("mapPath").scrollLeft=$("mapPath").scrollWidth;
    }
  } catch (e) { $("pathError").textContent=e.message; }
}
$("browseFolder").onclick=()=>browse(editing ? "folder" : "content");
$("browseFile").onclick=()=>browse("map");

function listMaps() {
  const list=$("mapList");
  list.replaceChildren();
  sources.forEach((source,i)=>{
    if (!source) return;
    const group=document.createElement("optgroup");
    group.label=i ? "自定义地图" : "CARLA 官方";
    for (const m of source.maps) {
      const option=new Option(m.name,m.path);
      option.title=m.path;
      group.append(option);
    }
    list.append(group);
  });
  list.disabled=!list.options.length;
  if (map) list.value=map.path;
}
async function loadMap(path) {
  const note=$("note"), list=$("mapList");
  $("refresh").disabled=list.disabled=$("paths").disabled=true;
  note.className="";
  note.hidden=false;
  note.textContent="正在读取 "+path.split(/[\\/]/).pop()+"…";
  try {
    const data=await post("/map",{path});
    const changed=map?.path!==data.path, shouldFit=changed || zoom===1;
    const next=prepare(data);
    if (changed) {
      cursor=pin=drag=null;
      customized=pendingPlan=false;
    }
    map=next;
    images.clear();
    updateImagery(data.imagery);
    setMode(!key || (!changed && lines));
    setPin(pin,true);
    $("time").textContent="已读取 "+data.read;
    $("elevationHint").hidden=!map.tiles.every(t=>t.z>=3);
    $("source").textContent=(data.level ? data.name+".umap　/　" : "")+data.name+".xodr";
    $("source").title=data.path+" · 修改于 "+data.modified;
    $("stats").textContent=data.roads+" 条道路记录　"+data.junctions+" 个路口　"+data.links+" 条车道连接";
    for (const b of $("filters").children)
      b.querySelector("small").textContent=map.km[b.dataset.kind].toFixed(2)+" km";
    if (shouldFit) reset();
    note.hidden=true;
  } catch (err) {
    if ($("settings").open) {
      note.hidden=true;
      throw err;
    }
    note.className="error";
    note.textContent=(map?"读取失败，已保留上次结果。":"读取失败。")+"\n"+err.message;
  } finally {
    $("refresh").disabled=!map;
    $("paths").disabled=false;
    list.disabled=!list.options.length;
    if (map) list.value=map.path;
  }
}
async function chooseSource(index, path, initial=false) {
  $("apply").disabled=$("restore").disabled=true;
  $("paths").disabled=true;
  $("pathError").textContent="";
  try {
    if (initial) {
      const [official,custom]=await post("/maps/initial",{});
      sources[0]=official;
      sources[1]=custom;
      index=official ? 0 : 1;
      listMaps();
    }
    const source=initial ? sources[index] : await post("/maps",{path,custom:!!index});
    const target=source.maps.find(m=>m.path===map?.path) ||
      source.maps.find(m=>m.name==="Town10HD") || source.maps[0];
    await loadMap(target.path);
    sources[index]=source;
    listMaps();
    $("settings").close();
    if (!initial) {
      try {
        await post("/maps/remember",{official:sources[0]?.root,custom:sources[1]?.root});
      } catch (e) { renderMessage("已加载地图，路径未保存。"+e.message); }
    }
  } catch (e) {
    if (!$("settings").open) {
      $("note").hidden=true;
      openPaths(index);
    }
    $("pathError").textContent=/^\[WinError [23]\]/.test(e.message)
      ? "找不到该路径，请检查文件或文件夹是否存在。" : e.message;
  } finally { $("apply").disabled=$("restore").disabled=$("paths").disabled=false; }
}
$("restore").onclick=()=>chooseSource(0,"");
$("pathForm").onsubmit=e=>{
  e.preventDefault();
  chooseSource(editing,$("mapPath").value.trim());
};
$("mapList").onchange=e=>loadMap(e.target.value);
$("refresh").onclick=()=>loadMap(map.path);
new ResizeObserver(resize).observe(canvas);
updateFilters();
chooseSource(0,"",true);
