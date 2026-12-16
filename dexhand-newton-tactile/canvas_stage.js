// Fixed-camera software view for browsers without a working WebGL renderer.
function makeCanvasStage() {
  const stage = $("stage");
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D unavailable");
  stage.prepend(canvas);
  $("stageHint").textContent = "固定视角 · 二维投影";
  $("reset").disabled = true;

  // Extremal points from each CAD mesh preserve the projected shape of each link.
  const links = data.meshes.map(mesh => {
    const xyz = unpack(mesh.vertices), indices = new Set();
    for (const dx of [-1, 0, 1]) for (const dy of [-1, 0, 1]) for (const dz of [-1, 0, 1]) {
      if (!dx && !dy && !dz) continue;
      let best = 0, highest = -Infinity;
      for (let i = 0; i < xyz.length; i += 3) {
        const dot = dx * xyz[i] + dy * xyz[i+1] + dz * xyz[i+2];
        if (dot > highest) { highest = dot; best = i; }
      }
      indices.add(best);
    }
    return Array.from(indices, i => xyz.subarray(i, i+3));
  });
  function hull(points) {
    const sorted = points.slice().sort((a,b) => a[0]-b[0] || a[1]-b[1]);
    function edge(order) {
      const result = [];
      for (const p of order) {
        while (result.length >= 2) {
          const a=result[result.length-2], b=result[result.length-1];
          if ((b[0]-a[0])*(p[1]-a[1]) > (b[1]-a[1])*(p[0]-a[0])) break;
          result.pop();
        }
        result.push(p);
      }
      result.pop();
      return result;
    }
    return edge(sorted).concat(edge(sorted.reverse()));
  }
  function drawScene() {
    const w=stage.clientWidth, h=stage.clientHeight, dpr=Math.min(2,window.devicePixelRatio||1);
    if (!w || !h) return;
    if (canvas.width!==Math.round(w*dpr) || canvas.height!==Math.round(h*dpr)) {
      canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
    }
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
    const scale=Math.min(h/.27,w/.24);
    function project(x,y,z) {
      x-=.015;y-=.018;z-=.265;
      return [w/2+scale*(.389*x+.921*y),h/2+scale*(.202*x-.085*y-.976*z),
              .9*x-.38*y+.22*z];
    }
    const layers=links.map((link,l)=>{
      const off=(frame*links.length+l)*16,m=run.pose;
      const pts=link.map(([x,y,z])=>project(
        m[off]*x+m[off+4]*y+m[off+8]*z+m[off+12],
        m[off+1]*x+m[off+5]*y+m[off+9]*z+m[off+13],
        m[off+2]*x+m[off+6]*y+m[off+10]*z+m[off+14]));
      return {z:pts.reduce((sum,p)=>sum+p[2],0)/pts.length, outline:hull(pts)};
    });
    const center=manual?manual.center:run.center.subarray(frame*3,frame*3+3);
    if ($("showBall").checked) {
      const ball=project(...center);
      layers.push({z:ball[2],ball});
    }
    for(const layer of layers.sort((a,b)=>a.z-b.z)) {
      ctx.beginPath();
      if(layer.ball) {
        ctx.arc(layer.ball[0],layer.ball[1],run.radius*scale,0,Math.PI*2);
        ctx.fillStyle="rgba(52,196,181,.48)";ctx.strokeStyle="#9ce5df";
      } else {
        layer.outline.forEach(([x,y],i)=>{if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y);});
        ctx.closePath();ctx.fillStyle="#8d9fa1";ctx.strokeStyle="#50666c";
      }
      ctx.fill();ctx.stroke();
    }
    const n=run.moduleId.length,key=$("mode").value;
    for(let j=0;j<n;j++) {
      const i=frame*n+j, on=contactAt(i);
      if(!on&&!$("idle").checked)continue;
      const p=project(run.world[i*3],run.world[i*3+1],run.world[i*3+2]);
      ctx.beginPath();ctx.arc(p[0],p[1],on?4.5:1.8,0,Math.PI*2);
      ctx.fillStyle=cssColors[shade(i,key)];ctx.fill();
    }
  }
  observeSize(stage,()=>{if(run)drawScene();});
  return {setRun(){},update:drawScene,draw(){},reset(){}};
}
