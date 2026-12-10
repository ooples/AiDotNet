import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import ts from 'typescript';

// A plan change on a card-free trial: Stripe's portal cancels the trial when such a change is
// confirmed, so billing-portal must ask for a payment method instead of offering the change.
function fixture({status='trialing',subPm=null,customerPm=null}={}) {
  let handler;
  const sessions=[];
  const client={
    auth:{getUser:async()=>({data:{user:{id:'owner',email:'owner@example.test'}},error:null})},
    from(table){
      const filters=[];
      const rows=table==='profiles'?[{id:'owner',stripe_customer_id:'cus_owner',subscription_tier:'pro'}]
        :table==='billing_customers'?[{user_id:'owner',customer_id:'cus_owner'}]:[];
      const q={select(){return q;},eq(k,v){filters.push([k,v]);return q;},
        single:async()=>({data:rows.find(r=>filters.every(([k,v])=>r[k]===v)),error:null}),
        maybeSingle:async()=>q.single(),
        then(resolve,reject){return Promise.resolve({data:rows.filter(r=>filters.every(([k,v])=>r[k]===v)),error:null}).then(resolve,reject);}};
      return q;
    },
  };
  const price=(id,tier)=>({id,active:true,type:'recurring',metadata:{tier},recurring:{interval:'month'},product:'prod_'+tier,unit_amount:100});
  const pro=price('price_pro','pro'), ent=price('price_ent','enterprise');
  const sub={id:'sub_1',status,created:1,default_payment_method:subPm,default_source:null,cancel_at_period_end:false,cancel_at:null,current_period_end:2,
    items:{data:[{id:'si_1',quantity:1,price:pro}]}};
  class Stripe {
    static createFetchHttpClient(){return {};}
    subscriptions={list:()=> (async function*(){yield sub;})()};
    customers={retrieve:async()=>({id:'cus_owner',default_source:null,invoice_settings:{default_payment_method:customerPm}})};
    prices={list:()=> (async function*(){yield pro;yield ent;})()};
    billingPortal={configurations:{list:()=> (async function*(){})(),create:async()=>({id:'bpc_fixture'})},
      sessions:{create:async params=>{sessions.push(params);return {url:'https://billing.stripe.com/fixture'};}}};
  }
  const compile=source=>ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022,esModuleInterop:true}}).outputText;
  const ownership={};
  runInNewContext(compile(readFileSync(new URL('../../supabase/functions/_shared/checkout-ownership.ts',import.meta.url),'utf8')),{exports:ownership});
  runInNewContext(compile(readFileSync(new URL('../../supabase/functions/billing-portal/index.ts',import.meta.url),'utf8')),{
    exports:{},Request,Response,console:{error(){}},
    Deno:{env:{get:()=> 'fixture-config'}},
    require(id){
      if(id.includes('deno.land')) return {serve:fn=>{handler=fn;}};
      if(id.endsWith('/cors.ts')) return {withCors:fn=>fn,websiteOrigin:()=> 'https://test.aidotnet.dev'};
      if(id.includes('supabase-js')) return {createClient:()=>client};
      if(id.includes('stripe@')) return Stripe;
      if(id.endsWith('/checkout-ownership.ts')) return ownership;
      throw new Error('Unexpected import '+id);
    },
  });
  const send=body=>handler(new Request('https://fixture.invalid/billing-portal',{method:'POST',headers:{authorization:'Bearer fixture'},body:JSON.stringify(body)}));
  return {sessions,changePlan:()=>send({action:'change_plan',tier:'enterprise',interval:'month'})};
}

test('a card-free trial is sent to add a payment method, never to confirm the plan change',async()=>{
  const f=fixture();
  const res=await f.changePlan();
  assert.equal(res.status,200);
  assert.equal((await res.json()).payment_method_required,true);
  assert.equal(f.sessions.length,1);
  assert.equal(f.sessions[0].flow_data.type,'payment_method_update');
  assert.equal(f.sessions[0].flow_data.subscription_update_confirm,undefined);
});

for (const [name,opts] of [['a trial with a subscription card',{subPm:'pm_sub'}],['a trial with a customer card',{customerPm:'pm_cus'}],['an active subscription',{status:'active'}]]) {
  test(`${name} confirms the plan change in the portal`,async()=>{
    const f=fixture(opts);
    const res=await f.changePlan();
    assert.equal(res.status,200);
    assert.equal(f.sessions[0].flow_data.type,'subscription_update_confirm');
    assert.equal(f.sessions[0].flow_data.subscription_update_confirm.items[0].price,'price_ent');
  });
}
