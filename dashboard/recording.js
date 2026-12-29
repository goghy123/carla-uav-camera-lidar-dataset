"use strict";

(() => {
  let cards=[], locked=false, timer, monitor, queue=null, external=true, loading=false;
  const all=$("allMaps"), batch=$("batchNumber"), status=$("recordStatus");
  const weatherBoxes=[...$("weatherChecks").querySelectorAll("input")];
  const names=Object.fromEntries(weatherBoxes.map(b=>[b.value,b.parentNode.textContent.trim()]));
  const weather=()=>weatherBoxes.filter(b=>b.checked).map(b=>b.value);
  const pad=n=>String(n).padStart(3,"0");
  const next=item=>1+Math.max(0,...weather().map(w=>item.used[w].at(-1)||0));
  const suggested=()=>pad(Math.max(1,...cards.map(c=>next(c.item))));
  const valid=s=>/^\d{1,9}$/.test(s) && Number(s)>0;
  const api=async (action,data={})=>(await post("/record/"+action,data)).json();
  const kind=$("clientKind"), root=$("clientRoot"), engine=$("engineRoot");
  let defaults, paths={}, loaded=false;
  function client() {
    const options={kind:kind.value,root:root.value.trim()};
    if(kind.value==="source") options.engine=engine.value.trim();
    return options;
  }
  function showClient(options) {
    kind.value=options.kind;
    $("engineRow").hidden=kind.value!=="source";
    root.value=root.title=options.root;
    engine.value=engine.title=options.engine||"";
    paths[kind.value]=client();
  }
  kind.onchange=()=>{
    showClient(paths[kind.value] || {...defaults[kind.value],kind:kind.value});
    refresh();
  };
  $("resetClient").onclick=()=>{
    showClient({...defaults[kind.value],kind:kind.value});
    refresh();
  };
  for(const input of [root,engine]) {
    input.oninput=()=>{
      input.title=input.value;
      paths[kind.value]=client();
      loaded=false;
      status.textContent="路径已修改，按回车或点击「刷新地图」检查客户端。";
      render();
    };
    input.onkeydown=e=>{if(e.key==="Enter") refresh();};
  }
  async function browse(input,type) {
    if(locked) return;
    locked=true;
    render();
    let path;
    try {
      path=await (await post("/choose",{kind:type,directory:input.value})).json();
    } catch(e) {status.textContent=e.message;}
    finally {locked=false;}
    if(!path) return render();
    input.value=path;
    input.oninput();
    await refresh();
  }
  $("browseClient").onclick=()=>browse(root,"client");
  $("browseEngine").onclick=()=>browse(engine,"engine");
  const labels={queued:"等待中",active:"录制中",done:"录制完成",stopped:"已停止",
    cancelled:"已取消",skipped:"未启动",failed:"录制失败"};

  function view(record) {
    $("analysisMode").setAttribute("aria-pressed",!record);
    $("recordMode").setAttribute("aria-pressed",record);
    $("analysisView").hidden=record;
    $("recordView").hidden=!record;
    document.title=(record?"数据集录制":"数据集分析")+" · CARLA UAV";
    if (record && !locked) refresh();
  }
  $("analysisMode").onclick=()=>view(false);
  $("recordMode").onclick=()=>view(true);
  $("reloadMaps").onclick=()=>refresh(true);
  $("datasetTab").addEventListener("click",()=>{
    if (!$("recordView").hidden && !locked) refresh();
  });

  function create(item,old) {
    const {name,routes}=item;
    const label=element("label",null,$("mapChecks"));
    const check=element("input",null,label);
    check.type="checkbox";
    check.checked=old?.check.checked ?? false;
    element("span",name,label);
    const card=element("article",null,$("mapCards"));
    const row=element("div",null,card);
    row.className="recordRow";
    element("h2",name,row);
    const button=element("button","录制",row);
    const fields=element("div",null,card);
    fields.className="recordFields";
    const route=element("select",null,element("label","飞行路线",fields));
    for (const r of routes) route.add(new Option(r.key,r.key));
    if (!routes.length) route.add(new Option("暂无路线",""));
    route.value=routes.find(r=>r.key===old?.route.value)?.key ?? routes.find(r=>!r.error)?.key ?? route.value;
    const number=element("input",null,element("label","保存编号",fields));
    Object.assign(number,{inputMode:"numeric",maxLength:9,autocomplete:"off",
      value:old?.manual?old.number.value:pad(next(item))});
    const paths=element("div",null,card);
    const detail=element("div",null,card);
    detail.className="recordRow recordDetail";
    const message=element("span",null,detail), distance=element("span",null,detail);
    const bar=element("progress",null,card);
    bar.setAttribute("aria-label",name+" 航线进度（米）");
    const c={item,check,card,route,number,button,paths,message,distance,bar,manual:old?.manual};
    check.onchange=render;
    number.oninput=()=>{c.manual=true;render();};
    number.onblur=()=>{if (valid(number.value)) number.value=pad(Number(number.value));render();};
    route.onchange=render;
    button.onclick=()=>start([c]);
    return c;
  }

  function render() {
    const chosen=weather();
    let available=0, selected=0, blocked=false;
    for (const c of cards) {
      const {item,route,number,check,button,card}=c;
      const r=item.routes.find(r=>r.key===route.value);
      const id=Number(number.value),invalid=!valid(number.value);
      const jobs=(queue?.jobs||[]).filter(j=>j.name===item.name && j.number===id &&
        j.route===route.value && chosen.includes(j.weather));
      const running=jobs.find(j=>j.state==="active"), failed=jobs.find(j=>j.state==="failed");
      const job=running || failed || jobs.find(j=>j.state==="queued") || jobs.find(j=>j.state==="stopped") || jobs.at(-1);
      const done=!!chosen.length && chosen.every(w=>jobs.some(j=>j.weather===w && j.state==="done"));
      let conflict=false;
      c.paths.replaceChildren();
      for (const w of chosen) {
        const entry=jobs.find(j=>j.weather===w);
        const taken=item.used[w].includes(id);
        const line=element("div",null,c.paths);
        line.className="weatherLine";
        line.dataset.state=entry?.state || (taken?"failed":"");
        element("span",names[w],line);
        element("span",labels[entry?.state] || (taken?"编号已占用":""),line);
        const path=element("p",item.folders[w]+"/",c.paths);
        element("wbr",null,path);
        element("span",invalid?"…":"run_"+String(id).padStart(4,"0"),path);
        path.className="recordPath";
        if (taken && !done) conflict=true;
      }
      const error=item.error || r?.error || (!chosen.length?"请勾选天气":invalid?"请输入正整数编号":
        conflict && !locked?"编号已占用，请更换":"");
      const unavailable=!!item.error || !item.routes.some(o=>!o.error);
      if (unavailable) check.checked=false;
      if (!unavailable) available++;
      if (check.checked) {
        selected++;
        if (error || done) blocked=true;
      }
      check.disabled=locked || unavailable;
      route.disabled=locked || !item.routes.length;
      number.disabled=locked;
      number.setAttribute("aria-invalid",invalid || (conflict && !locked));
      card.dataset.state=running?"active":done?"done":"";
      button.disabled=locked || !loaded || external || !!error || done;
      button.textContent=running?(running.stopping?"停止中":"录制中"):done?"录制完成":job?.state==="queued"?"等待中":"录制";
      button.setAttribute("aria-label",item.name+" "+button.textContent);
      c.message.classList.toggle("recordError",!!error || !!failed);
      c.message.textContent=failed?"录制失败":error || job?.stage || "路线长度";
      const length=job?.length ?? r?.length;
      c.distance.textContent=length ? (job?job.distance.toFixed(1)+" / ":"")+length.toFixed(1)+" m":"";
      c.bar.max=length || 1;
      c.bar.value=job?.distance || 0;
    }
    all.checked=!!available && selected===available;
    all.indeterminate=selected>0 && selected<available;
    all.disabled=locked || !available;
    $("allWeather").checked=chosen.length===weatherBoxes.length;
    $("allWeather").indeterminate=chosen.length>0 && chosen.length<weatherBoxes.length;
    for (const b of [$("allWeather"),...weatherBoxes]) b.disabled=locked;
    batch.disabled=locked || !cards.length;
    const ids=new Set(cards.map(c=>c.number.value));
    if (document.activeElement!==batch) batch.value=ids.size===1?cards[0].number.value:"";
    batch.placeholder=ids.size>1?"各不相同":"";
    batch.classList.toggle("mixed",ids.size>1);
    $("suggestNumber").hidden=ids.size<=1 || locked || !chosen.length;
    $("suggestNumber").textContent="统一使用 "+suggested();
    $("reloadMaps").disabled=locked;
    $("clientSettings").disabled=locked || !defaults;
    $("recordAll").disabled=locked || !loaded || external || !chosen.length || !selected || blocked;
    $("recordAll").textContent=locked?"处理中…":selected?"一键录制（"+selected*chosen.length+" 项）":"一键录制";
  }
  all.onchange=()=>{
    for (const c of cards) if (!c.check.disabled) c.check.checked=all.checked;
    render();
  };
  function changeWeather() {
    for (const c of cards) if (!c.manual) c.number.value=pad(next(c.item));
    render();
  }
  for (const b of weatherBoxes) b.onchange=changeWeather;
  $("allWeather").onchange=()=>{
    for (const b of weatherBoxes) b.checked=$("allWeather").checked;
    changeWeather();
  };
  batch.oninput=()=>{
    for (const c of cards) {
      c.number.value=batch.value;
      c.manual=true;
    }
    render();
  };
  $("suggestNumber").onclick=()=>{
    batch.value=suggested();
    batch.oninput();
  };
  batch.onblur=()=>{
    if (valid(batch.value)) {
      batch.value=pad(Number(batch.value));
      for (const c of cards) c.number.value=batch.value;
    }
    render();
  };
  $("recordAll").onclick=()=>start(cards.filter(c=>c.check.checked));

  function sync(data,restore=false) {
    const {running,jobs,cancelling}=data;
    locked=running;
    queue=data;
    if (restore && running) {
      showClient(jobs[0].client);
      for (const b of weatherBoxes) b.checked=jobs.some(j=>j.weather===b.value);
    }
    for (const c of cards) {
      const list=jobs.filter(j=>j.name===c.item.name);
      if (restore && running) {
        c.check.checked=!!list.length;
        if (list.length) {
          c.number.value=pad(list[0].number);
          c.route.value=list[0].route;
        } else if (!c.manual) c.number.value=pad(next(c.item));
      }
      for (const job of list) {
        const used=c.item.used[job.weather];
        if (job.saved && !used.includes(job.number)) {
          used.push(job.number);
          used.sort((a,b)=>a-b);
        }
      }
    }
    const current=jobs.find(j=>j.state==="active");
    const failed=jobs.find(j=>j.state==="failed");
    const done=jobs.filter(j=>j.state==="done").length;
    $("stopActions").hidden=!running;
    $("stopOne").disabled=!current || !!current.finishing || !!current.stopping || cancelling;
    $("stopAll").disabled=!!cancelling;
    if (running) {
      const stage=current?.stopping&&!current.finishing?"正在安全停止":current?.stage;
      status.textContent=current?[jobs.indexOf(current)+1+" / "+jobs.length,current.name,names[current.weather],stage,
        cancelling?"已取消待录项":""].filter(Boolean).join(" · "):"正在切换任务…";
    } else {
      status.textContent=failed?failed.name+" · "+names[failed.weather]+" 录制失败，队列已停止。"+failed.stage:restore?"":
        "队列已结束 · 完成 "+done+" / "+jobs.length+" 项"+(done<jobs.length?" · 已停止或取消 "+(jobs.length-done)+" 项":"");
    }
    render();
    clearTimeout(timer);
    if (running) timer=setTimeout(poll,1000);
  }
  let revision=0;
  async function poll() {
    const rev=revision;
    try {
      const data=await api("status");
      if (rev===revision) sync(data);
    } catch {
      if (rev===revision) {status.textContent="连接中断，正在重新连接…";timer=setTimeout(poll,3000);}
    }
  }
  async function inspect() {
    clearTimeout(monitor);
    if (!locked && ($("recordView").hidden || $("datasetView").hidden)) return;
    const was=external, rev=revision;
    try {
      const info=await api("simulator");
      external=info.busy;
      $("simulatorState").textContent=[info.state,info.map].filter(Boolean).join(" · ");
      if (external && !locked && !loading) {
        const data=await api("status");
        if (rev===revision && data.running) sync(data,true);
      }
    } catch {
      external=true;
      $("simulatorState").textContent="无法检测模拟器，正在重试…";
    }
    if (was!==external) render();
    clearTimeout(monitor);
    monitor=setTimeout(inspect,3000);
  }
  async function refresh(reset=false) {
    if (locked) return;
    locked=loading=true;
    loaded=false;
    revision++;
    clearTimeout(timer);
    status.textContent="正在检索地图…";
    inspect();
    render();
    try {
      if(!defaults) {
        const data=await api("clients");
        defaults=data.defaults;
        showClient(data.active || {...defaults.release,kind:"release"});
      }
      const previous=reset?[]:cards;
      queue=null;
      cards=[];
      $("mapCards").replaceChildren();
      $("mapChecks").replaceChildren();
      for await (const item of events("/record/catalog",{client:client()})) {
        if (item.type==="error") throw Error(item.error);
        if (item.jobs) {
          loaded=true;
          return sync(item,true);
        }
        cards.push(create(item,previous.find(c=>c.item.name===item.name)));
        status.textContent="已读取 "+cards.length+" 张地图…";
        render();
      }
      throw Error("地图读取中断，请刷新");
    } catch(e) { locked=false; status.textContent=e.message; render(); }
    finally {loading=false;}
  }
  async function start(list) {
    if (locked || !loaded || external || !list.length) return;
    const jobs=list.map(({item,route,number})=>({name:item.name,number:Number(number.value),
      route:route.value,digest:item.routes.find(r=>r.key===route.value).digest}));
    revision++;
    locked=true;
    status.textContent="正在检查模拟器、路线与保存编号…";
    render();
    try { sync(await api("start",{jobs,weathers:weather(),client:client()})); }
    catch(e) { locked=false; status.textContent=e.message; render(); }
  }
  async function stop(allJobs) {
    const current=queue.jobs.find(j=>j.state==="active") || queue.jobs[0];
    revision++;
    clearTimeout(timer);
    $("stopOne").disabled=$("stopAll").disabled=true;
    try { sync(await api("stop",{id:current.id,all:allJobs})); }
    catch(e) {status.textContent=e.message;timer=setTimeout(poll,1000);}
  }
  $("stopOne").onclick=()=>stop(false);
  $("stopAll").onclick=()=>stop(true);
})();
