/* 按完整对话轮数汇总情绪；不使用随机触发概率。浏览器和测试共用此文件。 */
(function (root) {
  "use strict";
  const personalities = [
    { id: "enthusiastic", name: "热情活泼", short: "热情", rounds: 1, rhythm: "每1轮反馈", description: "总是积极回应你，充满活力。" },
    { id: "playful", name: "俏皮互动", short: "俏皮", rounds: 2, rhythm: "每2轮反馈", description: "喜欢参与互动，偶尔调皮一下。" },
    { id: "gentle", name: "温柔陪伴", short: "温柔", rounds: 4, rhythm: "每4轮反馈", description: "温柔地陪在你身边，适时回应。" },
    { id: "quiet", name: "安静内敛", short: "安静", rounds: 8, rhythm: "每8轮反馈", description: "安静，但认真倾听。" },
    { id: "rational", name: "理性克制", short: "理性", rounds: 0, rhythm: "安静倾听", description: "只用文字陪伴，不触发气囊。" }
  ].map(item => Object.freeze(item));
  Object.freeze(personalities);

  class FeedbackWindow {
    constructor(personalityId = "enthusiastic") {
      this.personality = personalities.find(p => p.id === personalityId) || personalities[0];
      this.reset();
    }
    reset() {
      this.samples = [];
      this.lastEmotion = null;
      this.completedRounds = 0;
    }
    select(id) {
      const next = personalities.find(p => p.id === id);
      if (!next) throw new Error("未知性格：" + id);
      if (next.id === this.personality.id) return false;
      this.personality = next;
      const previous = this.lastEmotion;
      this.reset(); // 切换性格后，从下一轮重新积累，旧窗口不混入新窗口。
      this.lastEmotion = previous;
      return true;
    }
    get progress() { return this.samples.length; }

    accept(emotion, taxonomy) {
      const specs = new Map(taxonomy.clusters.map(spec => [spec.id, spec]));
      // 使用本轮 Raw 标签投票，避免 Stable 的历史惯性被重复计入新窗口。
      const id = emotion?.raw?.cluster_id;
      if (!specs.has(id)) return null;
      this.completedRounds++;
      if (!this.personality.rounds) return null;
      this.samples.push(emotion);
      if (this.samples.length < this.personality.rounds) return null;

      const samples = this.samples;
      this.samples = []; // 每轮只属于一个窗口，反馈后清空，不使用滑动窗口重复触发。
      const counts = Object.create(null);
      for (const sample of samples) counts[sample.raw.cluster_id] = (counts[sample.raw.cluster_id] || 0) + 1;
      const most = Math.max(...Object.values(counts));
      // 并列时，选择在窗口中最后出现的情绪，优先表达较近的感受。
      const winner = [...samples].reverse().find(sample => counts[sample.raw.cluster_id] === most);
      const spec = specs.get(winner.raw.cluster_id);
      const scores = Object.fromEntries([...specs.keys()].map(key => [key, (counts[key] || 0) / samples.length]));
      const result = {
        ...winner,
        stable_cluster: spec,
        stable: {
          ...winner.stable,
          cluster_id: spec.id,
          scores,
          ema_valence: spec.valence,
          ema_arousal: spec.arousal,
          switched: this.lastEmotion?.stable.cluster_id !== spec.id,
          switch_reason: "feedback_window",
          pending_cluster_id: null,
          pending_streak: 0
        },
        // 本次由网页汇总后发送；不继承任意单轮的硬件发送结果。
        arduino_dispatch: null,
        feedback_window: { personality: this.personality.id, rounds: samples.length, counts }
      };
      this.lastEmotion = result;
      return result;
    }
  }
  const api = { personalities, FeedbackWindow };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.MomoFeedback = api;
})(globalThis);
