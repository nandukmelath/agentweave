# Agentic AI and RAG — Course Notes

## Large Language Models
Large Language Models (LLMs) are transformer networks trained on massive text corpora to predict the next token. Prompt engineering shapes their behaviour, and in-context learning lets them adapt from examples in the prompt without weight updates. LLMs can hallucinate — state facts that are not grounded in evidence.

## Retrieval-Augmented Generation
Retrieval-Augmented Generation (RAG) reduces hallucination by retrieving relevant documents from a knowledge base and conditioning the LLM's answer on them. A RAG pipeline loads documents, splits them into chunks, embeds the chunks into vectors, stores them in a vector database, retrieves the most similar chunks for a query, and generates a grounded answer that cites its sources.

## Vector Databases and Retrieval
A vector database stores embeddings and supports similarity search using cosine distance. Hybrid retrieval fuses dense semantic search with sparse lexical BM25 search using Reciprocal Rank Fusion. Advanced retrievers include contextual compression, which trims documents to relevant sentences, and the parent-document retriever, which searches small child chunks but returns their larger parent chunks. Reranking with Maximal Marginal Relevance improves diversity of results.

## Agents and Tool Calling
An AI agent uses an LLM to decide which actions to take. The ReAct framework interleaves Reasoning and Acting: the agent produces a thought, chooses a tool, observes the result, and repeats until it can answer. Agents use memory to remember prior turns and can call tools such as calculators, Python, SQL databases, and web APIs. Structured output forces the model to return machine-readable JSON.

## LangGraph and Reflection
LangGraph models an agent workflow as a stateful graph with nodes and conditional edges, allowing cycles. Reflection and Reflexion agents critique their own output and revise it, improving faithfulness over several iterations. Agentic RAG adds a grading step that decides whether to retrieve more context before answering.

## Multi-Agent Systems
Multi-agent systems coordinate several specialised agents. Frameworks like CrewAI, AutoGen, and BeeAI let a Planner, Researcher, Writer, and Critic collaborate. The evaluator-optimizer pattern has one agent produce work while another grades it and requests fixes until quality passes. Multimodal agents extend this to images through captioning, document inspection, and visual question answering. Responsible AI requires redacting personal data, avoiding harmful content, and disclosing that answers are AI-generated.
