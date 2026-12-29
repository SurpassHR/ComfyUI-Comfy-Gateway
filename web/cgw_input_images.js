import { app } from "/scripts/app.js";

const MAX_IMAGES = 9;

function syncSize(node) {
  if (typeof node.computeSize === "function") {
    node.size = node.computeSize();
  }
  node.setDirtyCanvas?.(true, true);
}

function syncOutputs(node) {
  if (!node.outputs) {
    node.outputs = [];
  }
  if (node.outputs.length === 0 && typeof node.addOutput === "function") {
    node.addOutput("image0", "IMAGE");
  }
  // Collapse trailing unused outputs down to the highest connected one + 1.
  while (node.outputs.length > 1) {
    const lastIdx = node.outputs.length - 1;
    const prevIdx = node.outputs.length - 2;
    const lastEmpty = !(node.outputs[lastIdx].links || []).length;
    const prevEmpty = !(node.outputs[prevIdx].links || []).length;
    if (lastEmpty && prevEmpty) {
      if (typeof node.removeOutput === "function") {
        node.removeOutput(lastIdx);
      } else {
        node.outputs.pop();
      }
    } else {
      break;
    }
  }
  const lastIdx = node.outputs.length - 1;
  const lastConnected = (node.outputs[lastIdx]?.links || []).length > 0;
  if (node.outputs.length < MAX_IMAGES && lastConnected) {
    node.addOutput(`image${node.outputs.length}`, "IMAGE");
  }
  node.outputs.forEach((output, idx) => {
    output.name = `image${idx}`;
    output.label = `image${idx}`;
  });
  syncSize(node);
}

function isTargetNode(node) {
  return node && (node.type === "CGWInputImages" || node.comfyClass === "CGWInputImages");
}

app.registerExtension({
  name: "ComfyGateway.InputImages",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "CGWInputImages") {
      return;
    }
    const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = originalOnNodeCreated?.apply(this, arguments);
      syncOutputs(this);
      // Some ComfyUI builds populate outputs after onNodeCreated; defer one tick.
      queueMicrotask(() => syncOutputs(this));
      return r;
    };
    const originalOnConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function (slotType) {
      const r = originalOnConnectionsChange?.apply(this, arguments);
      if (slotType === LiteGraph.OUTPUT) {
        syncOutputs(this);
      }
      return r;
    };
    const originalOnConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = originalOnConfigure?.apply(this, arguments);
      syncOutputs(this);
      return r;
    };
  },
  nodeCreated(node) {
    if (isTargetNode(node)) {
      syncOutputs(node);
      queueMicrotask(() => syncOutputs(node));
    }
  },
  loadedGraphNode(node) {
    if (isTargetNode(node)) {
      syncOutputs(node);
    }
  },
});
