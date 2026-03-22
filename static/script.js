const canvas = document.getElementById("drawCanvas");
const ctx = canvas.getContext("2d");

ctx.fillStyle = "#000";
ctx.fillRect(0,0,280,280);
ctx.strokeStyle = "#fff";
ctx.lineWidth = 12;  // MNIST-like stroke
ctx.lineCap = "round";
ctx.lineJoin = "round";

let drawing=false, hasDrawing=false;

function getPos(e){
  const r=canvas.getBoundingClientRect();
  const src = e.touches ? e.touches[0] : e;
  return { x: src.clientX - r.left, y: src.clientY - r.top };
}

canvas.addEventListener("mousedown", e=>{ drawing=true; ctx.beginPath(); const p=getPos(e); ctx.moveTo(p.x,p.y); });
canvas.addEventListener("mousemove", e=>{ if(!drawing)return; const p=getPos(e); ctx.lineTo(p.x,p.y); ctx.stroke(); hasDrawing=true; });
canvas.addEventListener("mouseup", ()=>drawing=false);
canvas.addEventListener("mouseleave", ()=>drawing=false);

canvas.addEventListener("touchstart", e=>{ e.preventDefault(); drawing=true; ctx.beginPath(); const p=getPos(e); ctx.moveTo(p.x,p.y); }, {passive:false});
canvas.addEventListener("touchmove", e=>{ e.preventDefault(); if(!drawing)return; const p=getPos(e); ctx.lineTo(p.x,p.y); ctx.stroke(); hasDrawing=true; }, {passive:false});
canvas.addEventListener("touchend", ()=>drawing=false);

document.getElementById("clearBtn").addEventListener("click", ()=>{
  ctx.fillStyle="#000";
  ctx.fillRect(0,0,280,280);
  hasDrawing=false;
});

document.getElementById("predictBtn").addEventListener("click", ()=>{
  if(!hasDrawing){ alert("Draw a digit first!"); return; }
  const imgData=canvas.toDataURL("image/png");
  fetch("/predict", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({image:imgData})})
  .then(res=>res.json())
  .then(data=>{
      if(data.error){ alert("Prediction failed: "+data.error); return; }
      document.getElementById("annDigit").innerText=data.ann.digit;
      document.getElementById("annConfPct").innerText=(data.ann.confidence*100).toFixed(2)+"%";
      document.getElementById("cnnDigit").innerText=data.cnn.digit;
      document.getElementById("cnnConfPct").innerText=(data.cnn.confidence*100).toFixed(2)+"%";
  })
  .catch(err=>{ alert("Prediction request failed"); console.error(err); });
});