from __future__ import annotations


def linear_regression_graphviz() -> str:
    """Graphviz DOT for the computational graph of y_hat = w*x + b."""
    return r'''
digraph G {
    graph [rankdir=LR, bgcolor="transparent", pad="0.3", nodesep="0.6", ranksep="0.8"];
    node [shape=rect, style="rounded,filled", fontname="Inter", fontsize=12, color="#CBD5E1", fillcolor="#F8FAFC"];
    edge [color="#64748B", arrowsize=0.8, fontname="Inter", fontsize=10];

    x [label="xᵢ\nĐiểm giữa kỳ", fillcolor="#ECFEFF"];
    y [label="yᵢ\nĐiểm cuối kỳ thật", fillcolor="#FDF2F8"];
    w [label="w\nweight", fillcolor="#EEF2FF"];
    b [label="b\nbias", fillcolor="#EEF2FF"];

    multiply [label="zᵢ = w · xᵢ", shape=ellipse, fillcolor="#FFFFFF"];
    add [label="ŷᵢ = zᵢ + b", shape=ellipse, fillcolor="#FFFFFF"];
    subtract [label="eᵢ = ŷᵢ − yᵢ", shape=ellipse, fillcolor="#FFFFFF"];
    square [label="ℓᵢ = 1/2 · eᵢ²", shape=ellipse, fillcolor="#FFFFFF"];
    mean [label="L = mean(ℓᵢ)", shape=ellipse, fillcolor="#FFF7ED"];
    gradients [label="Backward pass\n∂L/∂w, ∂L/∂b", fillcolor="#F0FDF4"];
    update [label="Update\nw := w − α∂L/∂w\nb := b − α∂L/∂b\nα = 0.01", fillcolor="#FFFBEB"];

    x -> multiply;
    w -> multiply;
    multiply -> add;
    b -> add;
    add -> subtract;
    y -> subtract;
    subtract -> square;
    square -> mean;
    mean -> gradients;
    gradients -> update;
    update -> w [style=dashed, label="next epoch"];
    update -> b [style=dashed, label="next epoch"];
}
'''


def mermaid_graph() -> str:
    return """
flowchart LR
    X[x_i: điểm giữa kỳ] --> MUL[z_i = w*x_i]
    W[w: weight] --> MUL
    MUL --> ADD[ŷ_i = z_i + b]
    B[b: bias] --> ADD
    ADD --> ERR[e_i = ŷ_i - y_i]
    Y[y_i: điểm cuối kỳ thật] --> ERR
    ERR --> LOSS_SAMPLE[ℓ_i = 1/2*e_i^2]
    LOSS_SAMPLE --> LOSS[L = mean(ℓ_i)]
    LOSS --> GRAD[Backward pass: ∂L/∂w, ∂L/∂b]
    GRAD --> UPDATE[w,b := w,b - α*gradient]
    UPDATE -. epoch tiếp theo .-> W
    UPDATE -. epoch tiếp theo .-> B
""".strip()
