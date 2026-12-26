// Optional at run time: only the local ONNX embedder and reranker import it.
declare module '@huggingface/transformers' {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  export const pipeline: (task: string, model?: string) => Promise<any>;
}
