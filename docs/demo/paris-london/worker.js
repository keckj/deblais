// SPDX-License-Identifier: MIT OR Apache-2.0
import {loadPlan} from './plan.js?v=1';
import {renderer} from './render.js?v=1';

let draw;
self.onmessage=async ({data})=>{
  try{
    if(data.canvas){
      draw=renderer(data.canvas,await loadPlan());
      self.postMessage({ready:true});
    }else self.postMessage({count:draw(data)});
  }catch{
    self.postMessage({failed:true});
  }
};
