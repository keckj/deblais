// SPDX-License-Identifier: MIT OR Apache-2.0
// Draws the grains at time t of the displacement interpolation: every grain
// moves in a straight line from Paris to its assigned point in London.
export function renderer(canvas, {pairs,bounds,groupSize}) {
  const ctx = canvas.getContext('2d',{alpha:false});
  let bins, frame, colors;
  const lookup = new Uint32Array(256);
  return ({t, zoom, cx, cy, size}) => {
    if (canvas.width !== size || !frame) {
      canvas.width = canvas.height = size;
      frame = ctx.createImageData(size,size);
      colors = new Uint32Array(frame.data.buffer);
      bins = new Uint32Array(size*size);
    }
    bins.fill(0);
    // Leave room for the half-width of roads cut by the edge of the study area.
    const world = 65535*1.004, border=(world-65535)/2;
    const scale = zoom*size/world;
    const left = cx*world-border-size/(2*scale), top = cy*world-border-size/(2*scale);
    const right = left+size/scale, bottom = top+size/scale;
    const near = zoom>=24;
    const dots = [];
    const w = 1-t;
    let visible = 0;
    for (let g=0, start=0; g<bounds.length; g+=8,start+=groupSize*4) {
      if (zoom>1 && (w*bounds[g+4]+t*bounds[g+6]<left || w*bounds[g]+t*bounds[g+2]>=right ||
                     w*bounds[g+5]+t*bounds[g+7]<top || w*bounds[g+1]+t*bounds[g+3]>=bottom)) continue;
      const end=Math.min(pairs.length,start+4*groupSize);
      for(let i=start;i<end;i+=4){
        const x=(w*pairs[i]+t*pairs[i+2]-left)*scale;
        const y=(w*pairs[i+1]+t*pairs[i+3]-top)*scale;
        if(x<0 || x>=size || y<0 || y>=size)continue;
        visible++;
        if(near)dots.push(x,y,Math.imul(i/4,0x9e3779b1)>>>30);
        else bins[(y|0)*size+(x|0)]++;
      }
    }
    if (near) {
      ctx.fillStyle='#0b1114';ctx.fillRect(0,0,size,size);
      const palette=['#c3d5d4','#e8ece3','#adc2c6','#f5f0df'];
      const radius=Math.max(.8,Math.min(3.8,Math.sqrt(zoom)*size/3400));
      for(let shade=0;shade<4;shade++){
        ctx.fillStyle=palette[shade];ctx.beginPath();
        for(let i=0;i<dots.length;i+=3){
          if(dots[i+2]!==shade)continue;
          ctx.moveTo(dots[i]+radius,dots[i+1]);
          ctx.arc(dots[i],dots[i+1],radius,0,Math.PI*2);
        }
        ctx.fill();
      }
    } else {
      const exposure=Math.min(1.8,.025*(size/720)**2*zoom**1.6);
      for(let i=0;i<256;i++){
        const v=1-Math.exp(-exposure*i);
        lookup[i]=(255<<24)|((20+204*v)<<16)|((17+221*v)<<8)|(11+226*v);
      }
      for(let i=0;i<bins.length;i++) colors[i]=lookup[Math.min(255,bins[i])];
      ctx.putImageData(frame,0,0);
    }
    return visible;
  };
}
