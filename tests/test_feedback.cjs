const { test } = require('node:test');
const assert = require('node:assert/strict');
const { FeedbackWindow } = require('../demo/static/assets/personality/feedback.js');
const taxonomy = { clusters: ['joy', 'warmth', 'calm', 'sadness', 'anger'].map((id, index) => ({ id, valence: index / 5, arousal: .5, arduino_cmd: String(index + 1) })) };
const emotion = (raw, stable = raw) => ({ raw: { cluster_id: raw }, stable: { cluster_id: stable }, arduino_dispatch: { sent: true, cmd: '5' } });

for (const [personality, rounds] of [['enthusiastic', 1], ['playful', 2], ['gentle', 4], ['quiet', 8]]) {
  test(`${personality} emits exactly once per ${rounds} complete rounds, including identical windows`, () => {
    const window = new FeedbackWindow(personality);
    let outputs = 0;
    for (let i = 1; i <= rounds * 3; i++) {
      const result = window.accept(emotion('calm'), taxonomy);
      assert.equal(!!result, i % rounds === 0);
      if (result) {
        outputs++;
        assert.equal(result.stable.cluster_id, 'calm');
        assert.equal(result.feedback_window.rounds, rounds);
        assert.equal(result.arduino_dispatch, null);
      }
    }
    assert.equal(outputs, 3);
    assert.equal(window.progress, 0);
  });
}

test('majority uses each turn raw label rather than historical stable inertia', () => {
  const window = new FeedbackWindow('gentle');
  const sequence = ['sadness', 'joy', 'sadness', 'anger'];
  const result = sequence.map(id => window.accept(emotion(id, 'anger'), taxonomy)).at(-1);
  assert.equal(result.stable.cluster_id, 'sadness');
  assert.equal(result.stable_cluster.arduino_cmd, '4');
  assert.deepEqual({ ...result.feedback_window.counts }, { sadness: 2, joy: 1, anger: 1 });
  assert.equal(result.stable.scores.sadness, .5);
});

test('a tie chooses the emotion most recently expressed within that window', () => {
  const window = new FeedbackWindow('gentle');
  const result = ['joy', 'sadness', 'joy', 'sadness'].map(id => window.accept(emotion(id), taxonomy)).at(-1);
  assert.equal(result.stable.cluster_id, 'sadness');
});

test('rational listens indefinitely and changing personality discards an unfinished window', () => {
  const window = new FeedbackWindow('gentle');
  window.accept(emotion('joy'), taxonomy);
  window.accept(emotion('joy'), taxonomy);
  assert.equal(window.progress, 2);
  window.select('rational');
  for (let i = 0; i < 20; i++) assert.equal(window.accept(emotion('anger'), taxonomy), null);
  assert.equal(window.progress, 0);
  window.select('playful');
  assert.equal(window.accept(emotion('calm'), taxonomy), null);
  assert.equal(window.accept(emotion('calm'), taxonomy).stable.cluster_id, 'calm');
  window.accept(emotion('joy'), taxonomy);
  window.reset();
  assert.equal(window.personality.id, 'playful');
  assert.equal(window.lastEmotion, null);
  assert.equal(window.accept(emotion('joy'), taxonomy), null);
});

test('confirming the same personality preserves progress, while invalid results do not count', () => {
  const window = new FeedbackWindow('playful');
  window.accept(emotion('joy'), taxonomy);
  assert.equal(window.select('playful'), false);
  assert.equal(window.accept(null, taxonomy), null);
  assert.equal(window.accept(emotion('unknown'), taxonomy), null);
  assert.equal(window.progress, 1);
  assert.equal(window.accept(emotion('sadness'), taxonomy).stable.cluster_id, 'sadness');
});
