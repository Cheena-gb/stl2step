"""Acyclic model graph. A derived node may only refer to existing nodes."""


class ModelGraph:
    def __init__(self):
        self.dependencies = {}
        self._consumers = {}
        self._evaluate = {}
        self._values = {}

    def _register(self, node, parents):
        if node in self.dependencies or any(p not in self.dependencies for p in parents):
            raise ValueError(f"重複ノードまたは未登録の依存先: {node}")
        self.dependencies[node] = parents
        self._consumers[node] = []
        for parent in parents:
            self._consumers[parent].append(node)

    def source(self, node, value):
        self._register(node, ())
        self._values[node] = value

    def derived(self, node, parents, evaluate):
        self._register(node, tuple(parents))
        self._evaluate[node] = evaluate

    def replace(self, node, value):
        if node not in self.dependencies or node in self._evaluate:
            raise ValueError(f"入力ノードではありません: {node}")
        self._values[node] = value
        pending = self._consumers[node].copy()
        seen = set()
        while pending:
            child = pending.pop()
            if child not in seen:
                seen.add(child)
                self._values.pop(child, None)
                pending.extend(self._consumers[child])

    def get(self, node):
        if node not in self._values:
            self._values[node] = self._evaluate[node](*(self.get(p) for p in self.dependencies[node]))
        return self._values[node]
