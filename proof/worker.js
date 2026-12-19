let model, draft, setup;
onmessage = event => {
  try {
    const {weights, options, measure} = event.data;
    if (weights) {
      const start = performance.now();
      model = unpack(weights);
      const converted = performance.now();
      draft = distill(model);
      setup = {unpack: converted - start, distill: performance.now() - converted};
    }
    const value = measure ? benchmark(model, draft, options, 5) : generate(model, draft, options);
    postMessage({value, setup, measure});
  } catch (error) {
    postMessage({error: error.message});
  }
};
