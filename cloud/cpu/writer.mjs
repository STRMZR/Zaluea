// CPU-only writing model. It answers in a fixed JSON shape; write.mjs checks every answer against the source before it is kept. AGPL-3.0-only.
import {getLlama,LlamaChatSession,QwenChatWrapper} from 'node-llama-cpp';
export async function start(modelPath,{contextSize=6144,threads=4}={}){
 const llama=await getLlama({gpu:false,build:'never',progressLogs:false}),model=await llama.loadModel({modelPath,gpuLayers:0}),context=await model.createContext({contextSize,threads}),sequence=context.getSequence(),grammars=new Map();
 return {
  size:t=>model.tokenize(t).length,
  async ask(system,input,schema,o){const r=this.room(system);try{return await r.ask(input,schema,o)}finally{r.close()}},
  // One conversation that several roles take turns in. The evidence is read once, and everyone hears what was said before.
  room(system){
   const session=new LlamaChatSession({contextSequence:sequence,systemPrompt:system,chatWrapper:new QwenChatWrapper({variation:'3.5',thoughts:'discourage'})}),budgets={thoughtTokens:0};
   return {
    async ask(input,schema,{maxTokens=260,temperature=.3,reason=0}={}){
     const k=JSON.stringify(schema);if(!grammars.has(k))grammars.set(k,await llama.createGrammarForJsonSchema(schema));const grammar=grammars.get(k);
     // With reason set, the model first works through the problem in its own notes, then answers from them.
     if(reason){await session.prompt(input+'\n\nBefore answering, reason it through in short notes: what the evidence shows, what points the other way, what is only an assumption, whether the dates fit, and which explanation fits best. Notes only, no final answer yet.',{temperature:.4,maxTokens:reason,budgets,signal:AbortSignal.timeout(420000)});input='Now give the final answer, based on your notes and only on the evidence.'}
     return grammar.parse(await session.prompt(input,{grammar,temperature,maxTokens,budgets,signal:AbortSignal.timeout(420000)}));
    },
    close(){session.dispose()}
   };
  },
  async close(){await llama.dispose()}
 };
}
