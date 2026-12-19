import unittest

from langchain_core.documents import Document

from agentic_rag.graph.edges import check_hallucination, decide_route, grade_relevance
from agentic_rag.graph.state import merge_documents


class RoutingTests(unittest.TestCase):
    def test_targeted_routes(self):
        for route, node in [
            ("vector_only", "vector_search"),
            ("web_only", "web_search_tool"),
            ("sql_only", "sql_graph_tool"),
        ]:
            with self.subTest(route=route):
                self.assertEqual(decide_route({"route_decision": route}), node)

    def test_parallel_search_fans_out_once_per_source(self):
        nodes = decide_route({"route_decision": "parallel_all"})
        self.assertCountEqual(nodes, ["vector_search", "web_search_tool", "sql_graph_tool"])

    def test_rewrite_budget(self):
        state = {"relevance_status": "retry"}
        self.assertEqual(grade_relevance({**state, "retry_count": 2}), "retry")
        self.assertEqual(grade_relevance({**state, "retry_count": 3}), "pass")

    def test_generation_budget(self):
        state = {"hallucination_status": "regenerate"}
        self.assertEqual(check_hallucination({**state, "generation_retry_count": 1}), "regenerate")
        self.assertEqual(check_hallucination({**state, "generation_retry_count": 2}), "grounded")

    def test_document_merge_distinguishes_no_update_from_reset(self):
        old, new = Document(page_content="old"), Document(page_content="new")
        previous = [old]
        self.assertEqual(merge_documents(previous, None), [old])
        self.assertEqual(merge_documents(previous, []), [])
        self.assertEqual(merge_documents(previous, [new]), [old, new])
        self.assertEqual(previous, [old])
