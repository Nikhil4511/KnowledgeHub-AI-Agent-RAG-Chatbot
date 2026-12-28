from functools import partial

from langgraph.graph import END, START, StateGraph

from app.agents import nodes
from app.agents.state import RagDeps, RagState


def route_entry(state: RagState) -> str:
    # Only an explicit, structured user choice routes to MCP. Text found in documents or in the
    # question itself can never trigger a tool call.
    return "external_research" if state.get("external_tool") else "conversation_context"


def build_graph(deps: RagDeps):
    g = StateGraph(RagState)
    bind = lambda fn: partial(fn, deps=deps)  # noqa: E731

    g.add_node("question_input", bind(nodes.question_input))
    g.add_node("conversation_context", bind(nodes.conversation_context))
    g.add_node("query_processing", bind(nodes.query_processing))
    g.add_node("retrieval", bind(nodes.retrieval))
    g.add_node("reranking", bind(nodes.reranking))
    g.add_node("evidence_validation", bind(nodes.evidence_validation))
    g.add_node("answer_generation", bind(nodes.answer_generation))
    g.add_node("citation_validation", bind(nodes.citation_validation))
    g.add_node("abstain", bind(nodes.abstain))
    g.add_node("external_research", bind(nodes.external_research))
    g.add_node("final_response", bind(nodes.final_response))

    g.add_edge(START, "question_input")
    g.add_conditional_edges(
        "question_input",
        route_entry,
        {"external_research": "external_research", "conversation_context": "conversation_context"},
    )
    g.add_edge("conversation_context", "query_processing")
    g.add_edge("query_processing", "retrieval")
    g.add_edge("retrieval", "reranking")
    g.add_edge("reranking", "evidence_validation")
    g.add_conditional_edges(
        "evidence_validation",
        nodes.route_after_evidence,
        {"answer_generation": "answer_generation", "abstain": "abstain"},
    )
    g.add_edge("answer_generation", "citation_validation")
    g.add_edge("citation_validation", "final_response")
    g.add_edge("abstain", "final_response")
    g.add_edge("external_research", "final_response")
    g.add_edge("final_response", END)
    return g.compile()
