(()=>{
  'use strict';
  const $=id=>document.getElementById(id),form=$('analysis-form'),review=$('review'),button=$('analyze'),clear=$('clear'),status=$('status'),result=$('result'),empty=$('empty-state');
  const api=location.hostname==='ivishnu.kesug.com'?'https://ivishnu-feedback-nlp.onrender.com':location.origin;
  let controller=null,lastText='',complete=false;
  if(window.self!==window.top)document.body.classList.add('is-embedded');
  function idle(message='Ready when you are.'){
    result.hidden=true;empty.hidden=false;$('result-label').textContent='Awaiting a review';document.body.classList.remove('is-negative','has-error');status.textContent=message;complete=false;
  }
  function update(){
    $('character-count').textContent=review.value.length.toLocaleString()+' / 3,000';button.disabled=!!controller||review.value.trim().length<2;
    if(complete&&review.value.trim()!==lastText)idle('Review changed. Analyze again to update the result.');
  }
  review.addEventListener('input',update);
  clear.onclick=()=>{if(controller){controller.abort();return;}review.value='';lastText='';idle();update();review.focus();};
  form.onsubmit=async event=>{
    event.preventDefault();const text=review.value.trim();if(text.length<2||controller)return;
    idle();controller=new AbortController();const active=controller;review.disabled=true;button.disabled=true;button.textContent='Analyzing…';clear.textContent='Cancel';document.body.classList.add('is-loading');status.textContent='Analyzing your review…';$('result-label').textContent='Analysis in progress';
    const slow=setTimeout(()=>{status.textContent='This is taking longer. Free hosting may need a few minutes to wake up.';},8000);
    const timeout=setTimeout(()=>active.abort('timeout'),240000);
    try{
      const response=await fetch(api+'/predict',{method:'POST',headers:{'Content-Type':'application/json'},credentials:'omit',body:JSON.stringify({text}),signal:active.signal});
      const data=await response.json();if(!response.ok)throw Error(response.status===422?'Please enter a valid product review.':'The analysis service could not complete this request. Please try again.');
      if(typeof data.sentiment!=='string'||typeof data.topic!=='string'||typeof data.confidence!=='number'||data.confidence<0||data.confidence>1)throw Error('The service returned an incomplete result. Please try again.');
      const sentiment=data.sentiment.toLowerCase(),confidence=(data.confidence*100).toLocaleString(undefined,{maximumFractionDigits:2});
      $('sentiment').textContent=sentiment.charAt(0).toUpperCase()+sentiment.slice(1);$('confidence').textContent=confidence+'%';$('confidence-bar').style.width=(data.confidence*100)+'%';$('topic').textContent=data.topic;
      document.body.classList.toggle('is-negative',sentiment==='negative');empty.hidden=true;result.hidden=false;$('result-label').textContent='Analysis complete';status.textContent='Analysis complete. You can try another review.';lastText=text;complete=true;result.focus({preventScroll:true});
    }catch(error){
      idle();document.body.classList.add('has-error');
      if(active.signal.aborted)status.textContent=active.signal.reason==='timeout'?'The service took too long to respond. Please try again in a moment.':'Analysis cancelled.';
      else status.textContent=error instanceof TypeError?'Could not reach the analysis service. Please check your connection and try again.':error.message;
    }finally{
      clearTimeout(slow);clearTimeout(timeout);controller=null;review.disabled=false;button.innerHTML='Analyze feedback <span aria-hidden="true" class="button-icon">✦</span>';clear.textContent='Clear';document.body.classList.remove('is-loading');update();
    }
  };
})();
