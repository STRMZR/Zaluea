// CPU-only writing model. It answers in a fixed JSON shape; write.mjs checks every answer against the source before it is kept. AGPL-3.0-only.
import {getLlama,LlamaChatSession,QwenChatWrapper} from 'node-llama-cpp';
export async function start(modelPath,{contextSize=6144,threads=4}={}){
 const llama=await getLlama({gpu:false,build:'never',progressLogs:false}),model=await llama.loadModel({modelPath,gpuLayers:0}),context=await model.createContext({contextSize,threads}),sequence=context.getSequence(),grammars=new Map();
 return {
  size:t=>model.tokenize(t).length,
  async ask(system,input,schema,{maxTokens=260,temperature=.3}={}){
   const k=JSON.stringify(schema);if(!grammars.has(k))grammars.set(k,await llama.createGrammarForJsonSchema(schema));const grammar=grammars.get(k);
   const session=new LlamaChatSession({contextSequence:sequence,systemPrompt:system,chatWrapper:new QwenChatWrapper({variation:'3.5',thoughts:'discourage'})});
   try{return grammar.parse(await session.prompt(input,{grammar,temperature,maxTokens,budgets:{thoughtTokens:0},signal:AbortSignal.timeout(240000)}))}finally{session.dispose()}
  },
  async close(){await llama.dispose()}
 };
}
