import fc from 'fast-check';

// Property tests run at least 100 cases each (design: Testing Strategy). A test may ask for more
// with fc.assert(..., { numRuns }). To replay a failure, pass the reported seed and path to that
// fc.assert call.
export const MIN_PROPERTY_RUNS = 100;

fc.configureGlobal({ numRuns: MIN_PROPERTY_RUNS });
