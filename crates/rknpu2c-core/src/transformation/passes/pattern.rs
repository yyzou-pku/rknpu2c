// SPDX-License-Identifier: AGPL-3.0-only
//! MLIR-style `RewritePattern` / `PatternRewriter` / `PatternRewritePass` driver for `Graph IR`.
//!
//! Each pattern declares its [`MatchScope`] (`Ops(&[...])` for targeted op-level rewrites or
//! `WholeGraph` for multi-node structural transforms). When an op-level pattern matches, it emits
//! replacement nodes via [`PatternRewriter`] and the driver splices them in-place in topological
//! order with zero allocations on non-matching graphs.

use crate::ir::graph::{Graph, GraphNode, GraphOp, NodeId, TensorId};
use crate::target::TargetSpec;
use crate::transformation::passes::GraphPass;
use anyhow::Result;

/// Applicability scope of a [`RewritePattern`].
#[derive(Debug, Clone, Copy)]
pub enum MatchScope {
    /// Only visit live nodes whose `op.op_name()` is in this slice.
    Ops(&'static [&'static str]),
    /// Run once on the entire graph (for multi-node / cross-consumer structural rewrites).
    WholeGraph,
}

/// Scoped rewriter passed to [`RewritePattern::match_and_rewrite_op`].
pub struct PatternRewriter<'a> {
    pub graph: &'a mut Graph,
    emitted: Vec<GraphNode>,
    replaced: bool,
}

impl<'a> PatternRewriter<'a> {
    fn new(graph: &'a mut Graph) -> Self {
        Self {
            graph,
            emitted: Vec::new(),
            replaced: false,
        }
    }

    /// Emit a replacement node to be spliced in place of the matched op.
    pub fn emit(
        &mut self,
        name: impl Into<String>,
        op: GraphOp,
        inputs: Vec<TensorId>,
        outputs: Vec<TensorId>,
    ) {
        self.replaced = true;
        self.emitted.push(GraphNode {
            id: NodeId(0),
            name: name.into(),
            op,
            inputs,
            outputs,
            dead: false,
        });
    }

    /// Replace the matched op with a pre-built list of nodes.
    pub fn replace_with(&mut self, nodes: Vec<GraphNode>) {
        self.replaced = true;
        self.emitted.extend(nodes);
    }

    /// Erase the matched op (replace with 0 nodes).
    pub fn erase_op(&mut self) {
        self.replaced = true;
    }

    fn finish(self) -> Option<Vec<GraphNode>> {
        if self.replaced {
            Some(self.emitted)
        } else {
            None
        }
    }
}

/// A single self-contained Graph IR rewrite rule with an explicit [`MatchScope`].
pub trait RewritePattern {
    fn name(&self) -> &'static str;
    fn scope(&self) -> MatchScope;

    /// Called for each live node matching `MatchScope::Ops`.
    /// Return `Ok(true)` if the node was rewritten via `rewriter`.
    fn match_and_rewrite_op(
        &self,
        _node_id: NodeId,
        _rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Called once when `scope() == MatchScope::WholeGraph`.
    fn rewrite_graph(&self, _graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        Ok(false)
    }
}

/// A `GraphPass` that runs an ordered list of [`RewritePattern`]s, splicing op replacements
/// and rebuilding use-def chains between patterns whenever a rewrite fires.
pub struct PatternRewritePass {
    name: &'static str,
    patterns: Vec<Box<dyn RewritePattern>>,
}

impl PatternRewritePass {
    pub fn new(name: &'static str, patterns: Vec<Box<dyn RewritePattern>>) -> Self {
        Self { name, patterns }
    }

    pub fn single<P: RewritePattern + 'static>(pattern: P) -> Self {
        let name = pattern.name();
        Self {
            name,
            patterns: vec![Box::new(pattern)],
        }
    }
}

impl GraphPass for PatternRewritePass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn run(&self, graph: &mut Graph, target: &TargetSpec) -> Result<bool> {
        let mut any_changed = false;
        for pat in &self.patterns {
            let changed = match pat.scope() {
                MatchScope::WholeGraph => pat.rewrite_graph(graph, target)?,
                MatchScope::Ops(op_names) => apply_op_pattern(pat.as_ref(), op_names, graph, target)?,
            };
            if changed {
                graph.rebuild_use_def();
                any_changed = true;
            }
        }
        Ok(any_changed)
    }
}

fn apply_op_pattern(
    pat: &dyn RewritePattern,
    op_names: &[&str],
    graph: &mut Graph,
    target: &TargetSpec,
) -> Result<bool> {
    // Fast-path: skip scanning/allocating if no live node matches this pattern's scope.
    let orig_len = graph.nodes.len();
    let mut has_match = false;
    for i in 0..orig_len {
        let n = &graph.nodes[i];
        if !n.dead && op_names.contains(&n.op.op_name()) {
            has_match = true;
            break;
        }
    }
    if !has_match {
        return Ok(false);
    }

    let mut replacements: Vec<(usize, Vec<GraphNode>)> = Vec::new();
    for i in 0..orig_len {
        if graph.nodes[i].dead || !op_names.contains(&graph.nodes[i].op.op_name()) {
            continue;
        }
        let mut rewriter = PatternRewriter::new(graph);
        let matched = pat.match_and_rewrite_op(NodeId(i), &mut rewriter, target)?;
        if matched {
            if let Some(new_nodes) = rewriter.finish() {
                replacements.push((i, new_nodes));
            }
        }
    }

    if replacements.is_empty() {
        return Ok(false);
    }

    // Splice replacements in topological order in a single O(N) pass.
    let old_nodes = std::mem::take(&mut graph.nodes);
    let mut spliced = Vec::with_capacity(old_nodes.len() + replacements.len() * 4);
    let mut rep_iter = replacements.into_iter().peekable();
    for (idx, mut node) in old_nodes.into_iter().enumerate() {
        if rep_iter.peek().is_some_and(|(ri, _)| *ri == idx) {
            let (_, repl) = rep_iter.next().unwrap();
            for mut rn in repl {
                rn.id = NodeId(spliced.len());
                spliced.push(rn);
            }
        } else {
            node.id = NodeId(spliced.len());
            spliced.push(node);
        }
    }
    graph.nodes = spliced;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::{DType, QuantParam};

    struct ReluToGelu;
    impl RewritePattern for ReluToGelu {
        fn name(&self) -> &'static str {
            "ReluToGelu"
        }
        fn scope(&self) -> MatchScope {
            MatchScope::Ops(&["Relu"])
        }
        fn match_and_rewrite_op(
            &self,
            node_id: NodeId,
            rewriter: &mut PatternRewriter<'_>,
            _target: &TargetSpec,
        ) -> Result<bool> {
            let n = rewriter.graph.node(node_id);
            let (name, x, y) = (n.name.clone(), n.inputs[0], n.outputs[0]);
            rewriter.emit(name, GraphOp::Gelu, vec![x], vec![y]);
            Ok(true)
        }
    }

    #[test]
    fn pattern_rewriter_splices_only_matching_scope() {
        let mut g = Graph::default();
        let x = g.add_intermediate("x", vec![1, 16, 4, 4], DType::Int8, QuantParam::None);
        let m = g.add_intermediate("m", vec![1, 16, 4, 4], DType::Int8, QuantParam::None);
        let y = g.add_intermediate("y", vec![1, 16, 4, 4], DType::Int8, QuantParam::None);
        g.emit_relu("r0", x, m);
        g.emit_sigmoid("s0", m, y);

        let pass = PatternRewritePass::single(ReluToGelu);
        let changed = pass.run(&mut g, &TargetSpec::rv1126b()).unwrap();
        assert!(changed);
        assert_eq!(g.nodes.len(), 2);
        assert_eq!(g.nodes[0].op.op_name(), "Gelu");
        assert_eq!(g.nodes[1].op.op_name(), "Sigmoid");
        // Second run finds no Relu -> no-op.
        assert!(!pass.run(&mut g, &TargetSpec::rv1126b()).unwrap());
    }
}
