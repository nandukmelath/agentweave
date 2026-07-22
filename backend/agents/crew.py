"""Multi-agent orchestration (Unit 5: CrewAI / AutoGen / BeeAI concepts,
Coordination & Collaboration, Evaluator-Optimizer, Task Planning & Delegation).

Roles collaborate on a task. Two processes:
  * sequential  — Planner -> Researcher -> Writer -> Critic, hand-off in order
  * evaluator_optimizer — Writer drafts, Critic grades; loop revise until PASS
The manager streams each agent's turn to the trace (an AutoGen-style group chat).
"""
from __future__ import annotations
from ..rag.evaluation import rag_metrics


class Agent:
    def __init__(self, role, goal, llm, retriever=None, tools=None):
        self.role, self.goal, self.llm = role, goal, llm
        self.retriever, self.tools = retriever, tools or []

    def act(self, task, shared):
        ctxt = ""
        if self.retriever is not None:
            hits = self.retriever.retrieve(task, 4)
            ctxt = "\n".join(d.text for d, _ in hits)
            shared["context"] = (shared.get("context", "") + "\n" + ctxt).strip()
        prompt = f"You are the {self.role}. Goal: {self.goal}. Task: {task}\n{shared.get('scratchpad','')}"
        return self.llm.generate(prompt, context=ctxt or shared.get("context", ""),
                                 task=self._task_hint())

    def _task_hint(self):
        r = self.role.lower()
        if "plan" in r:
            return "plan"
        if "crit" in r or "eval" in r:
            return "critique"
        return "rag"


class Crew:
    def __init__(self, agents: list, process="sequential", llm=None,
                 max_rounds=2, ctx=None, node_id="crew"):
        self.agents = agents
        self.process = process
        self.llm = llm
        self.max_rounds = max_rounds
        self.ctx = ctx
        self.node_id = node_id

    def _emit(self, role, text):
        if self.ctx:
            self.ctx.note_llm(120)
            self.ctx.emit(self.node_id, "crew", "agent", role, text[:350])

    def kickoff(self, task):
        shared = {"scratchpad": "", "context": ""}
        if self.process == "evaluator_optimizer":
            return self._eval_opt(task, shared)
        return self._sequential(task, shared)

    def _sequential(self, task, shared):
        transcript = []
        for ag in self.agents:
            out = ag.act(task, shared)
            shared["scratchpad"] += f"\n[{ag.role}] {out}"
            transcript.append({"role": ag.role, "output": out})
            self._emit(ag.role, out)
        final = next((t["output"] for t in reversed(transcript)
                      if "writ" in t["role"].lower()),
                     transcript[-1]["output"] if transcript else "")
        return {"answer": final, "transcript": transcript,
                "metrics": rag_metrics(task, final, shared.get("context", ""))}

    def _eval_opt(self, task, shared):
        writer = next((a for a in self.agents if "writ" in a.role.lower()), self.agents[0])
        critic = next((a for a in self.agents if "crit" in a.role.lower()
                       or "eval" in a.role.lower()), self.agents[-1])
        transcript = []
        answer = writer.act(task, shared)
        self._emit(writer.role, answer)
        transcript.append({"role": writer.role, "output": answer})
        for rnd in range(self.max_rounds):
            grade = critic.act(task + "\n\nDRAFT:\n" + answer, shared)
            self._emit(critic.role, grade)
            transcript.append({"role": critic.role, "output": grade})
            m = rag_metrics(task, answer, shared.get("context", ""))
            if "PASS" in grade.upper() or m["groundedness"] >= 0.35:
                break
            shared["scratchpad"] = f"Critique to address:\n{grade}"
            answer = writer.act("Revise your draft addressing the critique. " + task, shared)
            self._emit(writer.role + " (revision)", answer)
            transcript.append({"role": writer.role + " (revision)", "output": answer})
        return {"answer": answer, "transcript": transcript,
                "metrics": rag_metrics(task, answer, shared.get("context", ""))}


def default_crew(llm, retriever=None, process="sequential", ctx=None, node_id="crew"):
    agents = [
        Agent("Planner", "break the task into a clear plan", llm),
        Agent("Researcher", "gather evidence from the knowledge base", llm, retriever=retriever),
        Agent("Writer", "write a grounded, well-structured answer", llm, retriever=retriever),
        Agent("Critic", "grade faithfulness and demand fixes", llm),
    ]
    return Crew(agents, process, llm, ctx=ctx, node_id=node_id)
