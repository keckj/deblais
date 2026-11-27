// SPDX-License-Identifier: MIT OR Apache-2.0
// Loads the optimal assignment: for each of the 10 million grains of Paris,
// the index of its grain in London, and the street segments both are drawn on.
export const particleCount=10_000_000;
const groupSize=512;
const asset=name=>new URL(name,import.meta.url);

async function unpack(name){
  const response=await fetch(asset(name));
  if(!response.ok)throw Error(name);
  const bytes=new Uint8Array(await response.arrayBuffer());
  if(bytes[0]!==31 || bytes[1]!==139)return bytes.buffer;
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

export async function loadPlan(){
  const inverse=new Uint32Array(particleCount);
  const partSize=particleCount/4;
  const [rawBlocks]=await Promise.all([
    unpack('streets.bin.gz'),
    ...Array.from({length:4},async (_,part)=>{
      const ids=new Uint32Array(await unpack('assignment-'+part+'.i32.gz'));
      if(ids.length!==partSize)throw Error('permutation length');
      for(let j=0;j<ids.length;j++){
        const target=ids[j];
        if(target>=particleCount || inverse[target])throw Error('invalid permutation');
        inverse[target]=1+part*partSize+j;
      }
    }),
  ]);
  const blocks=new Float32Array(rawBlocks);
  const pairs=new Float32Array(4*particleCount);
  if(blocks.length%13)throw Error('incomplete blocks');
  let id=0;
  for(let k=0;k<blocks.length;k+=13){
    const n=blocks[k];
    if(!Number.isInteger(n) || n<=0 || n+id>particleCount)throw Error('invalid count');
    let seed=Math.imul(k+1,0x9e3779b1);
    for(let i=0;i<n;i++,id++){
      seed=(Math.imul(seed,1664525)+1013904223)|0;
      const v=(seed>>>0)/2147483648-1, u=(i+.5)/n;
      const src=4*id, dst=4*(inverse[id]-1)+2;
      pairs[src]=blocks[k+1]+u*(blocks[k+3]-blocks[k+1])+v*blocks[k+5];
      pairs[src+1]=blocks[k+2]+u*(blocks[k+4]-blocks[k+2])+v*blocks[k+6];
      pairs[dst]=blocks[k+7]+u*(blocks[k+9]-blocks[k+7])+v*blocks[k+11];
      pairs[dst+1]=blocks[k+8]+u*(blocks[k+10]-blocks[k+8])+v*blocks[k+12];
    }
  }
  if(id!==particleCount)throw Error('incomplete count');
  // A box at time t is contained in the interpolation of its two endpoint boxes.
  const bounds=new Float32Array(8*Math.ceil(id/groupSize));
  for(let start=0,box=0;start<id;start+=groupSize,box+=8){
    const end=4*Math.min(id,start+groupSize);
    for(let axis=0;axis<4;axis++){
      let lo=Infinity,hi=-Infinity;
      for(let p=4*start+axis;p<end;p+=4){
        const x=pairs[p];if(x<lo)lo=x;if(x>hi)hi=x;
      }
      bounds[box+axis]=lo;bounds[box+axis+4]=hi;
    }
  }
  return {pairs,bounds,groupSize};
}
