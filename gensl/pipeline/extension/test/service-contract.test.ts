// The extension reads what the ported service actually sends: a real /v1/info body and a real plan
// (with its slg-motion/1 handoff and the gloss check), captured from pipeline/service.
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { recipientsFromInfo } from '../src/v1/audioConsent';
import { validPlans } from '../src/v1/router';

const fixture = JSON.parse(readFileSync(path.join(import.meta.dirname, 'fixtures/service-v1.json'), 'utf8')) as {
  info: unknown; plan: Record<string, unknown>;
};

describe('the ported service', () => {
  it('has an info body the consent disclosure accepts', () => {
    const recipients = recipientsFromInfo(fixture.info, 'http://127.0.0.1:8787');
    expect(recipients.map(r => r.role).sort()).toEqual(['generation_service', 'model_provider']);
  });

  it('sends plans the extension keeps, motion handoff included', () => {
    const plans = validPlans([fixture.plan]);
    expect(plans).toHaveLength(1);
    expect(plans[0]).toHaveProperty('motion');
    expect(plans[0]).toHaveProperty('check');
  });
});
