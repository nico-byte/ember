// Backward-pass stepper for docs/design/autograd.md. It does nothing on
// pages without the figure.
(function () {
  const steps = [
    { h: "Forward pass complete", b: "The tape contains four nodes. Each node keeps the tensors that its backward function needs. No gradients exist yet.", e: [] },
    { h: "Start at the loss", b: "The backward pass starts at the scalar loss. The gradient of the loss with respect to itself is 1.", e: ["dL/dL = 1"] },
    { h: "#3 cross_entropy backward", b: "One fused node calculates softmax and cross-entropy. Thus the gradient with respect to the logits is the predicted probabilities minus the one-hot labels, divided by the batch size.", e: ["dz = (softmax(z) − onehot(y)) / 128"] },
    { h: "#2 linear backward", b: "This node calculates three products. The next node uses dh. The node adds dW2 and db2 to the gradient buffers of the parameters.", e: ["dh  = dz · fc2.W        matmul      128×10 · 10×1024", "dW2 = dzᵀ · h           matmul_tn   10×128 · 128×1024", "db2 = Σrows dz"] },
    { h: "#1 relu backward", b: "Where the input of ReLU was positive, the gradient goes through. Where the input was not positive, the gradient is zero. The node uses the mask from the forward pass.", e: ["da1 = dh ⊙ [a1 > 0]"] },
    { h: "#0 linear backward", b: "The input x does not need a gradient. Thus the node does not calculate the 128×16384 product for dx. It calculates only the weight and bias gradients. dW1 is the largest matmul in the backward pass.", e: ["dW1 = da1ᵀ · x          matmul_tn   1024×128 · 128×16384", "db1 = Σrows da1", "dx  not calculated"] },
    { h: "Optimizer step", b: "Each parameter now has its gradient. The optimizer updates the parameters and sets the gradients to zero. Then the tape resets for the next batch.", e: ["W ← W − lr · dW   for fc1.W, fc1.b, fc2.W, fc2.b"] },
  ];
  const nodeStep = { n3: 2, n2: 3, n1: 4, n0: 5, vl: 1 };
  const parStep = { pW2: 3, pb2: 3, pW1: 5, pb1: 5 };

  function init() {
    const fig = document.getElementById("ember-graph");
    if (!fig || fig.dataset.ready) return;
    fig.dataset.ready = "1";
    const say = document.getElementById("ember-say");
    const count = document.getElementById("ember-count");
    const prev = document.getElementById("ember-prev");
    const next = document.getElementById("ember-next");
    const tape = document.querySelectorAll("#ember-tape tbody tr");
    const esc = (t) => t.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
    let s = 3;

    function show() {
      const st = steps[s];
      say.innerHTML = "<h4>" + esc(st.h) + "</h4><p>" + esc(st.b) + "</p>" +
        st.e.map((x) => '<div class="ember-eq">' + esc(x) + "</div>").join("");
      count.textContent = "Step " + s + " of " + (steps.length - 1);
      prev.disabled = s === 0;
      next.disabled = s === steps.length - 1;
      for (const g of fig.querySelectorAll("[data-s]")) g.classList.toggle("pend", +g.dataset.s > s);
      for (const [id, a] of Object.entries(nodeStep)) {
        const el = document.getElementById(id);
        el.classList.toggle("cur", a === s);
        el.classList.toggle("done", a < s);
      }
      for (const [id, a] of Object.entries(parStep)) {
        const el = document.getElementById(id);
        el.classList.toggle("cur", a === s || s === 6);
        el.classList.toggle("done", a < s && s !== 6);
      }
      tape.forEach((r, i) => {
        const a = 5 - i; // rows are nodes #0..#3, run at steps 5..2
        r.classList.toggle("ember-active", a === s);
        r.classList.toggle("ember-done", a < s);
      });
    }
    prev.addEventListener("click", () => { if (s > 0) { s--; show(); } });
    next.addEventListener("click", () => { if (s < steps.length - 1) { s++; show(); } });
    document.getElementById("ember-reset").addEventListener("click", () => { s = 0; show(); });
    show();
  }

  if (window.document$) window.document$.subscribe(init); // Material instant navigation
  else document.addEventListener("DOMContentLoaded", init);
})();
