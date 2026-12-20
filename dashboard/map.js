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
  const top=compact ? (routeDraft?.original?Math.min(214,height*.46):Math.min(162,height*.34)) : 0;
  const bottom=compact ? Math.min(60,height*.12) : 0;
  scale=zoom*Math.min(available/(map.right-map.left),
    Math.max(80,height-(compact?top+bottom:58))/(map.top-map.bottom));
  return [width/2+margin/2, (height+top-bottom)/2];
}
function world(px,py) {
  const [cx,cy]=layout();
  return [x+(px-cx)/scale, y-(py-cy)/scale];
}
function requestDraw() {
  if (drag || !cursor) $("tip").hidden=true;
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
  }
  if (cursor && !drag) inspect(...cursor);
  else if (cursor && !pin) showCoordinates(world(...cursor));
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
  if (selected.size) drawRoads(l,b,r,a);
  if (routeDraft || $("showRoute").checked) drawRoute(cx,cy);
}
function drawRoads(l,b,r,a) {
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

function plannedLine(samples) {
  const path=new Path2D();
  for (const [i,[u,v]] of samples.entries()) {
    if (i) path.lineTo(u,-v);
    else path.moveTo(u,-v);
  }
  return path;
}
function drawDirections(cx,cy,points) {
  const segments=routeDraft?.segments || [savedRoute?.planned_path || []];
  const spacing=95;
  let next=spacing/2;
  for (const segment of segments) {
    for (let i=1;i<segment.length;i++) {
      const [u,v]=segment[i-1], [a,b]=segment[i];
      const dx=a-u, dy=b-v, length=Math.hypot(dx,dy)*scale;
      if (!length) continue;
      for (;next<=length;next+=spacing) {
        const px=u+dx*next/length, py=v+dy*next/length;
        const sx=cx+(px-x)*scale, sy=cy+(py+y)*scale;
        if (sx<0 || sx>width || sy<0 || sy>height ||
            points.some(p=>Math.hypot(p.x-px,p.y-py)*scale<24)) continue;
        ctx.save();
        ctx.translate(sx,sy);
        ctx.rotate(Math.atan2(dy,dx));
        ctx.beginPath();
        ctx.moveTo(6,0); ctx.lineTo(-5,-4.5); ctx.lineTo(-3,0); ctx.lineTo(-5,4.5);
        ctx.closePath();
        ctx.stroke();
        ctx.fill();
        ctx.restore();
      }
      next-=length;
    }
  }
}
function drawRoute(cx,cy) {
  const points=routeDraft?.points || routePoints;
  const path=routeDraft?.path || routePath, color="#b51654";
  stroke(path,"#fff9e9",lines?4.5:5.5);
  stroke(path,color,lines?2.2:2.8);
  // Keep stars and sequence numbers upright at a fixed screen size.
  ctx.save();
  ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);
  ctx.fillStyle=color;
  ctx.strokeStyle="#fff9e9";
  ctx.lineWidth=3;
  drawDirections(cx,cy,points);
  ctx.font="bold 14px Segoe UI, sans-serif";
  const labels=new Map();
  for (const [i,{x:u,y:v}] of points.entries()) {
    const moving=drag?.anchor===i && drag.moved;
    const px=moving?drag.cursor[0]:cx+(u-x)*scale, py=moving?drag.cursor[1]:cy+(v+y)*scale;
    if (routeDraft?.original && routeDraft.index===i) {
      ctx.beginPath();
      ctx.arc(px,py,14,0,2*Math.PI);
      ctx.stroke();
      ctx.save();
      ctx.strokeStyle=color;
      ctx.lineWidth=1.75;
      ctx.stroke();
      ctx.restore();
    }
    ctx.beginPath();
    for (let j=0;j<10;j++) {
      const angle=Math.PI*j/5, radius=j%2?4.5:11;
      ctx.lineTo(px+radius*Math.sin(angle),py-radius*Math.cos(angle));
    }
    ctx.closePath();
    ctx.stroke();
    ctx.fill();
    const id=px+","+py;
    if (!labels.has(id)) labels.set(id,{px,py,numbers:[]});
    labels.get(id).numbers.push(i+1);
  }
  for (const {px,py,numbers} of labels.values()) {
    const label=numbers.join("/");
    const offset=routeDraft?.original && numbers.includes(routeDraft.index+1)?15:9;
    ctx.strokeText(label,px+offset,py-6);
    ctx.fillText(label,px+offset,py-6);
  }
  ctx.restore();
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
  $("guide").textContent=routeDraft?.original?anchorGuide():routeDraft?"点击地图添加锚点":pin?"仅平面坐标":"点击地图固定坐标";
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
function anchorTip(index) {
  const points=routeDraft?.points || routePoints;
  const {x,y}=points[index];
  const rows=[];
  // The same star can represent multiple visits at different distances.
  points.forEach((p,i)=>{
    if (p.x!==x || p.y!==y) return;
    const distance=anchorMeters[i];
    const z=Number.isFinite(p.z)?p.z.toFixed(3):"—";
    rows.push("锚点 "+(i+1)+"　·　累计里程 "+(distance==null?"—":distance.toFixed(1)+" m"),
              "CARLA (m)　X "+x.toFixed(3)+"　Y "+y.toFixed(3)+"　Z "+z);
  });
  return rows.join("\n");
}
function inspect(px,py) {
  cursor=[px,py];
  const point=world(px,py);
  if (!pin) showCoordinates(point);
  const index=anchorAt(point);
  canvas.style.cursor=index!==undefined && canDragAnchor()?"grab":"";
  const tip=$("tip");
  if (index!==undefined) {
    tip.textContent=anchorTip(index);
  } else {
    const hit=roadsAt(point,6/scale)[0];
    if (!hit) {
      tip.hidden=true;
      return;
    }
    tip.textContent=styles[hit.kind][0]+"   ·   道路 "+hit.id+"\n高程 "+hit.z.toFixed(2)+" m　纵坡 "+hit.grade.toFixed(2)+"%";
  }
  tip.hidden=false;
  const w=tip.offsetWidth, h=tip.offsetHeight;
  tip.style.left=Math.max(8,px+w+24>width?px-w-16:px+16)+"px";
  tip.style.top=Math.max(8,py+h+24>height?py-h-16:py+16)+"px";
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
  $("all").checked=selected.size===kinds.length;
  $("all").indeterminate=selected.size>0 && selected.size<kinds.length;
  $("all").parentElement.title=$("all").checked?"全不选":"全选";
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
$("all").onchange=()=>setFilters($("all").checked?kinds:[]);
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
function canDragAnchor() {
  return routeDraft?.original && !routeDraft.pending && !routeDraft.saving && !routeDraft.inserting;
}
function anchorAt([u,v],distance=14) {
  if (!routeDraft && !$("showRoute").checked) return;
  const points=routeDraft?.points || routePoints;
  let hit;
  points.forEach((p,i)=>{
    const d=Math.hypot(p.x-u,p.y+v)*scale;
    if (d<distance || (d===distance && i===routeDraft?.index)) {
      hit=i;
      distance=d;
    }
  });
  return hit;
}
canvas.onpointerdown=e=>{
  if (!map || !e.isPrimary || e.button!==0) return;
  canvas.setPointerCapture(e.pointerId);
  drag=[e.offsetX,e.offsetY,x,y];
  if (canDragAnchor()) drag.anchor=anchorAt(world(e.offsetX,e.offsetY),e.pointerType==="touch"?22:14);
  if (drag.anchor!==undefined) selectAnchor(drag.anchor);
};
canvas.onpointermove=e=>{
  if (!map || !e.isPrimary) return;
  if (!drag) return inspect(e.offsetX,e.offsetY);
  if (!drag.moved && Math.hypot(e.offsetX-drag[0],e.offsetY-drag[1])<4) return;
  drag.moved=true;
  cursor=[e.offsetX,e.offsetY];
  if (drag.anchor!==undefined) {
    drag.cursor=cursor;
    requestDraw();
    return;
  }
  x=drag[2]-(e.offsetX-drag[0])/scale;
  y=drag[3]+(e.offsetY-drag[1])/scale;
  requestDraw();
};
canvas.onpointerup=e=>{
  if (drag?.anchor!==undefined && e.isPrimary) {
    const {anchor,moved}=drag;
    drag=null;
    if (moved) modifyAnchor("move",anchor,world(e.offsetX,e.offsetY));
    requestDraw();
    return;
  }
  if (drag && !drag.moved && e.isPrimary && Math.hypot(e.offsetX-drag[0],e.offsetY-drag[1])<4)
    pickPoint(world(e.offsetX,e.offsetY));
  if (e.isPrimary) drag=null;
};
canvas.onlostpointercapture=()=>{drag=null; requestDraw();};
canvas.onpointerleave=()=>{
  cursor=null;
  $("tip").hidden=true;
  if (!pin) showCoordinates(null);
};
canvas.onkeydown=e=>{
  if (!map) return;
  if (routeDraft?.original) {
    if (e.key==="Delete") return $("deleteAnchor").click();
    if (e.key==="Escape") return selectAnchor(routeDraft.index);
    if (e.key==="Enter" && !routeDraft.inserting)
      return modifyAnchor("move",routeDraft.index,[x,y]);
  }
  switch (e.key) {
    case "Enter": pickPoint([x,y]); break;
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

let routeDirectory="", routeInfo, routeDraft, routePoints=[], routeRequest=0;
let routePath=new Path2D(), sampleCount=0, savedRoute, anchorMeters=[];
function resetRoute() {
  savedRoute=null;
  $("editRoute").disabled=true;
  routePoints=[];
  routePath=new Path2D();
  sampleCount=0;
}
function routeApi(action, data={}) {
  return post("/routes"+action,{path:map.path,...data});
}
// Segments are immutable and shared with undo history. Match the collector's XY distance.
const routeLengths=new WeakMap();
function lengthXY(points) {
  if (routeLengths.has(points)) return routeLengths.get(points);
  let meters=0;
  for (let i=1;i<points.length;i++) {
    const [a,b]=points[i-1], [u,v]=points[i];
    meters+=Math.hypot(u-a,v-b);
  }
  routeLengths.set(points,meters);
  return meters;
}
function routeStatus(message) {
  $("routeLength").hidden=!routeDraft && !savedRoute;
  const segments=routeDraft?.segments ?? savedRoute?.segments;
  anchorMeters=[0];
  for (const segment of segments || []) anchorMeters.push(anchorMeters.at(-1)+lengthXY(segment));
  const meters=segments ? anchorMeters.at(-1) : sampleCount>=2 ? lengthXY(savedRoute.planned_path) : null;
  $("routeMeters").value=meters===null?"—":meters.toFixed(1)+" m";
  const visible=routeDraft || $("showRoute").checked;
  $("routeStatus").classList.toggle("active",!!visible && !message);
  const count=routeDraft?.points.length ?? routePoints.length;
  const samples=routeDraft
    ? routeDraft.segments.reduce((n,segment,i)=>n+segment.length-(i?1:0),0)
    : sampleCount;
  $("routeStatus").textContent=message || (visible && (routeDraft || count || samples)
    ? count+" 个锚点 · "+(samples>=2?samples+" 个路径点":routeDraft?"至少 2 个":"缺少规划路径") : "");
  requestDraw();
}
async function readRoute() {
  const name=$("routeList").value, request=++routeRequest;
  resetRoute();
  $("routeError").textContent="";
  routeStatus(name?"正在读取路线…":"当前文件夹没有路线");
  if (!name) return;
  try {
    const data=await routeApi("/read",{directory:routeDirectory,name});
    if (request!==routeRequest) return;
    savedRoute=data;
    savedRoute.segments=splitRoute(data);
    routePoints=data.anchors;
    $("editRoute").disabled=false;
    routePath=plannedLine(data.planned_path);
    sampleCount=data.planned_path.length;
    routeStatus();
  } catch (e) {
    if (request!==routeRequest) return;
    routeStatus();
    $("routeError").textContent=e.message;
  }
}
async function loadRoutes(directory="",name="") {
  const request=++routeRequest, list=$("routeList");
  resetRoute();
  routeInfo=null;
  $("routes").hidden=false;
  $("routeError").textContent="";
  $("newRoute").disabled=$("showRoute").disabled=list.disabled=true;
  list.replaceChildren(new Option("读取中…",""));
  routeStatus();
  try {
    const info=await routeApi("",{directory});
    if (request!==routeRequest) return;
    routeInfo=info;
    routeDirectory=info.directory===info.default?"":info.directory;
    $("defaultFolder").hidden=!routeDirectory;
    $("routeFolder").title="选择路线文件夹 · "+info.directory;
    $("newRoute").disabled=false;
    list.replaceChildren(...info.names.map(n=>new Option(n,n)));
    if (!info.names.length) list.add(new Option("暂无路线",""));
    if (info.names.includes(name)) list.value=name;
    $("showRoute").disabled=list.disabled=!info.names.length;
    await readRoute();
  } catch (e) {
    if (request!==routeRequest) return;
    list.replaceChildren(new Option("读取失败",""));
    $("defaultFolder").hidden=false;
    $("routeError").textContent=e.message;
  }
}
$("showRoute").onchange=()=>routeStatus();
$("routeList").onchange=()=>{
  $("showRoute").checked=true;
  readRoute();
};
$("routeFolder").onclick=async()=>{
  const current=map;
  try {
    const directory=await post("/choose",{kind:"routes",directory:routeInfo?.directory || ""});
    if (!directory || current!==map || routeDraft) return;
    $("showRoute").checked=true;
    loadRoutes(directory);
  } catch (e) { $("routeError").textContent=e.message; }
};
$("defaultFolder").onclick=()=>loadRoutes();

function splitRoute({anchors,planned_path:samples}) {
  const segments=[];
  let start=0;
  const matches=(p,a)=>p && p[0]===a.x && p[1]===a.y && (a.z==null || p[2]==null || p[2]===a.z);
  if (anchors.length<2 || !matches(samples[0],anchors[0])) return null;
  for (let i=1;i<anchors.length;i++) {
    // Search forward, including when the route visits the same location twice.
    let end=i===anchors.length-1?samples.length-1:start+1;
    while (end<samples.length && !matches(samples[end],anchors[i])) end++;
    if (end>=samples.length || end<=start) return null;
    segments.push(samples.slice(start,end+1));
    start=end;
  }
  return segments;
}
function rebuildLine() {
  routeDraft.path=new Path2D();
  for (const segment of routeDraft.segments) routeDraft.path.addPath(plannedLine(segment));
}
function editRoute(edit,original=null) {
  if (original && (!original.segments || original.planned_path.some(p=>p[2]==null) ||
      original.anchors.some(a=>a.z==null || a.road_id==null || a.lane_id==null || a.section_id==null || a.s==null)))
    throw Error("原路线缺少完整车道信息或锚点与三维路径不匹配，无法编辑");
  const segments=original?original.segments:[];
  routeRequest++;
  routeDraft=edit?{original,points:original?.anchors.slice() || [],segments,history:[],index:0,
                   path:new Path2D(),pending:0,revision:0,
                   queue:Promise.resolve(),saving:false,valid:false}:null;
  $("routePicker").hidden=edit;
  $("routeEditor").hidden=!edit;
  for (const id of ["paths","mapList","refresh"]) $(id).disabled=edit;
  $("routeError").textContent="";
  setPin(null);
  canvas.style.cursor="";
  if (edit) {
    $("editTitle").textContent=original?"编辑 "+$("routeList").value:"新建路线";
    $("anchorTools").hidden=$("saveMode").hidden=!original;
    $("saveMode").value="copy";
    $("undoPoint").textContent=original?"撤销修改":"撤销上一点";
    $("editHint").textContent="点击吸附到驾驶车道，从第二点起沿路规划。";
    if (original) {
      rebuildLine();
      selectAnchor(0);
    }
    $("routeName").value=routeInfo.next;
    if (original) $("anchorList").focus();
    else $("routeName").select();
    validateName();
  } else {
    $("newRoute").focus();
  }
  routeStatus();
}
function editControls() {
  const {points,pending,saving,valid,original,history}=routeDraft;
  const busy=saving || !!pending;
  $("undoPoint").disabled=$("undoAll").disabled=busy || !(original?history.length:points.length);
  $("saveRoute").disabled=saving || !!pending || !valid || points.length<2;
  $("cancelRoute").disabled=$("saveMode").disabled=saving;
  $("routeName").disabled=saving || overwriteMode();
  $("saveRoute").textContent=overwriteMode()?"覆盖保存":original?"另存为新路线":"保存路线";
  $("anchorList").disabled=busy;
  $("insertAnchor").disabled=busy;
  $("deleteAnchor").disabled=busy || points.length<=2 || !!routeDraft.inserting;
  routeStatus(saving?"正在保存路线…":pending?(points.length?"正在规划路径…":"正在匹配驾驶车道…"):"");
}
function overwriteMode() {
  return routeDraft?.original && $("saveMode").value==="overwrite";
}
async function validateName() {
  const current=routeDraft, name=$("routeName").value;
  if (overwriteMode()) {
    current.valid=true;
    $("routeError").textContent="";
    editControls();
    return;
  }
  current.valid=false;
  editControls();
  try {
    await routeApi("/check",{name});
    if (current!==routeDraft || overwriteMode() || name!==$("routeName").value) return;
    current.valid=true;
    $("routeError").textContent="";
  } catch (e) {
    if (current!==routeDraft || overwriteMode() || name!==$("routeName").value) return;
    $("routeError").textContent=e.message;
  }
  editControls();
}
$("routeName").oninput=validateName;
$("saveMode").onchange=()=>{
  if (overwriteMode()) routeDraft.copyName=$("routeName").value;
  $("routeName").value=overwriteMode()?$("routeList").value:routeDraft.copyName;
  validateName();
};
async function startRoute(original) {
  const current=routeInfo;
  $("newRoute").disabled=$("editRoute").disabled=true;
  try {
    // A different tab or the CLI may have saved another version meanwhile.
    const info=await routeApi("");
    if (current!==routeInfo || $("routes").hidden || (original && original!==savedRoute)) return;
    routeInfo.next=info.next;
    editRoute(true,original);
  } catch (e) { $("routeError").textContent=e.message; }
  finally {
    if (current===routeInfo) {
      $("newRoute").disabled=false;
      $("editRoute").disabled=!savedRoute;
    }
  }
}
$("newRoute").onclick=()=>startRoute(null);
$("editRoute").onclick=()=>startRoute(savedRoute);
$("cancelRoute").onclick=()=>{
  if ((routeDraft.original?routeDraft.history.length:routeDraft.points.length) &&
      !confirm("放弃未保存的修改？")) return;
  editRoute(false);
  readRoute();
};
function anchorGuide() {
  if (!routeDraft.inserting) return "拖动星标调整锚点";
  return routeDraft.index===routeDraft.points.length-1?"点击地图追加锚点":"点击地图插入锚点";
}
function selectAnchor(index,inserting=false) {
  const draft=routeDraft;
  draft.index=index;
  draft.inserting=inserting;
  const list=$("anchorList");
  if (list.length!==draft.points.length)
    list.replaceChildren(...draft.points.map((_,i)=>new Option("锚点 "+(i+1),i)));
  list.selectedIndex=index;
  $("insertAnchor").setAttribute("aria-pressed",inserting);
  const last=index===draft.points.length-1;
  $("insertAnchor").textContent=inserting?"退出":last?"追加":"插入";
  $("guide").textContent=anchorGuide();
  $("editHint").textContent=last
    ?inserting?"点击地图，在终点后连续追加锚点。按 Esc 退出。":"拖动终点移位，或点击「追加」延长路线。"
    :inserting
    ?"点击地图，在 "+(index+1)+" 和 "+(index+2)+" 之间插入锚点。"
    :"拖动星标移位，或在 "+(index+1)+" 和 "+(index+2)+" 之间插入。";
  editControls();
}
$("anchorList").onchange=e=>selectAnchor(e.target.selectedIndex);
$("insertAnchor").onclick=()=>selectAnchor(routeDraft.index,!routeDraft.inserting);
$("deleteAnchor").onclick=()=>modifyAnchor("delete",routeDraft.index);

async function modifyAnchor(action,i,point) {
  const draft=routeDraft;
  if (!draft?.original || draft.pending || draft.saving || (point && !inMap(point))) return;
  const {points,segments,index,version}=draft;
  const inserting=action==="insert", deleting=action==="delete";
  if (deleting && points.length<=2) return;
  const previous=points[i-1], following=points[inserting?i:i+1];
  const first=Math.max(0,i-1);
  const remove=inserting?Number(!!following):Number(!!previous)+Number(!!following);
  draft.pending++;
  editControls();
  try {
    // Deleting an endpoint needs no replacement segment.
    let result={segments:[],version};
    if (!deleting || (previous && following)) {
      const input={previous,following,version,bridge:deleting};
      if (point) {
        const hits=roadsAt(point,.1,true);
        const road=hits.find(h=>!inserting && Number(h.id)===points[i].road_id) || hits[0];
        Object.assign(input,{x:point[0],y:-point[1],z:road?.z ?? 0});
      }
      result=await routeApi("/snap",input);
    }
    if (draft!==routeDraft) return;
    // Keep the old arrays for undo. Untouched segments are shared, never re-planned.
    const nextPoints=points.slice(), nextSegments=segments.slice();
    nextPoints.splice(i,inserting?0:1,...(deleting?[]:[result.anchor]));
    nextSegments.splice(first,remove,...result.segments);
    if (nextSegments.length!==nextPoints.length-1) throw Error("路径段不完整，未应用修改");
    draft.history.push({points,segments,index,version});
    Object.assign(draft,{points:nextPoints,segments:nextSegments,version:result.version});
    rebuildLine();
    selectAnchor(Math.min(i,nextPoints.length-1),inserting && !following && draft.inserting);
    if (draft.valid) $("routeError").textContent="";
  } catch (e) {
    if (draft===routeDraft) $("routeError").textContent=e.message;
  } finally {
    draft.pending--;
    if (draft===routeDraft) editControls();
  }
}
function pickPoint(point) {
  if (!routeDraft) return setPin(point);
  if (routeDraft.saving || !inMap(point)) return;
  if (routeDraft.original) {
    if (routeDraft.inserting) modifyAnchor("insert",routeDraft.index+1,point);
    return;
  }
  const current=routeDraft, revision=current.revision, [u,v]=point;
  const z=roadsAt(point,.1,true)[0]?.z ?? 0;
  current.pending++;
  editControls();
  // Only commit a point with its incoming segment. Drop queued clicks after a failure.
  current.queue=current.queue.then(async()=>{
    try {
      if (routeDraft!==current || revision!==current.revision) return;
      const previous=current.points.at(-1);
      const result=await routeApi("/snap",{x:u,y:-v,z,previous,version:current.version});
      if (routeDraft!==current) return;
      if (previous) {
        const [segment]=result.segments;
        if (segment.length<2) throw Error("未生成有效路径，请重新选点");
        current.path.addPath(plannedLine(segment));
        current.segments.push(segment);
      }
      current.version=result.version;
      current.points.push(result.anchor);
      if (current.valid) $("routeError").textContent="";
    } catch (e) {
      current.revision++;
      if (routeDraft===current) $("routeError").textContent=e.message;
    } finally {
      current.pending--;
      if (routeDraft===current) editControls();
    }
  });
}
function undoPoints(count) {
  if (routeDraft.original) {
    const snapshot=routeDraft.history.splice(-count)[0];
    Object.assign(routeDraft,snapshot);
    selectAnchor(snapshot.index);
  } else {
    routeDraft.points.length-=count;
    routeDraft.segments.length=Math.max(0,routeDraft.points.length-1);
  }
  rebuildLine();
  if (!routeDraft.points.length) routeDraft.version=undefined;
  if (routeDraft.valid) $("routeError").textContent="";
  editControls();
}
$("undoPoint").onclick=()=>undoPoints(1);
$("undoAll").onclick=()=>undoPoints(routeDraft.original?routeDraft.history.length:routeDraft.points.length);
$("saveRoute").onclick=async()=>{
  if ($("saveRoute").disabled) return;
  const overwrite=overwriteMode()?routeDraft.original.digest:null;
  if (overwrite && !confirm("确认覆盖 "+routeInfo.directory+"/"+$("routeList").value+".yaml？")) return;
  routeDraft.saving=true;
  $("routeError").textContent="";
  editControls();
  try {
    const saved=await routeApi("/save",{name:$("routeName").value,overwrite,directory:routeDirectory,anchors:routeDraft.points,
                                         segments:routeDraft.segments,version:routeDraft.version});
    routeDraft.saving=false;
    editControls();
    editRoute(false);
    $("showRoute").checked=true;
    loadRoutes(overwrite?routeDirectory:"",saved.name);
  } catch (e) {
    routeDraft.saving=false;
    $("routeError").textContent="保存失败，已保留锚点。"+e.message;
    editControls();
  }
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
  $("routes").hidden=true;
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
    if (changed) routeDirectory="";
    loadRoutes(routeDirectory,changed?"":$("routeList").value);
  } catch (err) {
    $("routes").hidden=!map;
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
