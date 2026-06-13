/**
 * Demo3 - LangChain 标准 AI Agent（流式输出版）
 * 架构：bindTools + 手动 Agent 循环 + SSE 流式推送
 *   - llmWithTools：非流式，用于判断是否调用工具
 *   - llmStream：流式，用于最终回答逐 token 推送
 */
const express = require('express');
const cors = require('cors');
const axios = require('axios');

const { ChatOpenAI } = require('@langchain/openai');
const { DynamicStructuredTool } = require('@langchain/core/tools');
const { HumanMessage, AIMessage, SystemMessage, ToolMessage } = require('@langchain/core/messages');
const { z } = require('zod');

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static(__dirname));

// 从环境变量读取（本地开发可在 .env 文件中配置）
const AI_KEY = process.env.AI_KEY || "sk-ffe37031688941a0ae45ebedbc9cccac";

// 会话历史（内存存储）
const sessionHistories = new Map();

// 天气代码映射
const WEATHER_CODES = {
  0: '晴天', 1: '主要晴朗', 2: '部分多云', 3: '阴天',
  45: '雾天', 48: '冻雾',
  51: '小毛毛雨', 53: '中毛毛雨', 55: '浓毛毛雨',
  61: '小雨', 63: '中雨', 65: '大雨',
  71: '小雪', 73: '中雪', 75: '大雪',
  80: '小阵雨', 81: '中阵雨', 82: '强阵雨',
  95: '雷暴', 96: '伴冰雹雷暴', 99: '强雷暴'
};

// ============================================================
// 工具：查询城市天气
// ============================================================
async function getCityLocation(city) {
  const res = await axios.get('https://geocoding-api.open-meteo.com/v1/search', {
    params: { name: city, count: 1, language: 'zh', format: 'json' }
  });
  if (!res.data.results?.length) throw new Error(`找不到城市：${city}`);
  const { latitude, longitude, name } = res.data.results[0];
  return { latitude, longitude, name };
}

const weatherTool = new DynamicStructuredTool({
  name: 'get_weather',
  description: '根据城市名称查询天气预报。用户询问天气、温度、是否下雨、出行建议时调用。',
  schema: z.object({
    city: z.string().describe('城市名称，如：北京、上海、石家庄'),
    days: z.number().min(1).max(7).default(3).describe('查询天数：1今天 2今明 3近三天（默认）')
  }),
  func: async ({ city, days = 3 }) => {
    const { latitude, longitude, name } = await getCityLocation(city);
    const res = await axios.get('https://api.open-meteo.com/v1/forecast', {
      params: {
        latitude, longitude,
        daily: 'weathercode,temperature_2m_max,temperature_2m_min,precipitation_sum,windspeed_10m_max',
        timezone: 'Asia/Shanghai',
        forecast_days: days
      }
    });
    const d = res.data.daily;
    const forecast = d.time.map((date, i) => ({
      日期: date,
      天气: WEATHER_CODES[d.weathercode[i]] || `代码${d.weathercode[i]}`,
      最高气温: `${d.temperature_2m_max[i]}°C`,
      最低气温: `${d.temperature_2m_min[i]}°C`,
      降水量: `${d.precipitation_sum[i]}mm`,
      最大风速: `${d.windspeed_10m_max[i]}km/h`
    }));
    return JSON.stringify({ 城市: name, 天气预报: forecast }, null, 2);
  }
});

const tools = [weatherTool];
const toolMap = new Map(tools.map(t => [t.name, t]));

// ============================================================
// LLM 实例
//   llmWithTools：非流式，绑定工具，用于 Agent 循环判断
//   llmStream：流式，用于最终回答的 token 推送
// ============================================================
const llmWithTools = new ChatOpenAI({
  modelName: 'deepseek-chat',
  openAIApiKey: AI_KEY,
  configuration: { baseURL: 'https://api.deepseek.com/v1' },
  temperature: 0.7,
  streaming: false
}).bindTools(tools);

const llmStream = new ChatOpenAI({
  modelName: 'deepseek-chat',
  openAIApiKey: AI_KEY,
  configuration: { baseURL: 'https://api.deepseek.com/v1' },
  temperature: 0.7,
  streaming: true
});

const SYSTEM_PROMPT = `你是一个专业、友善的天气助手，名叫"晴晴"。你具备以下能力：
1. 使用 get_weather 工具查询任意城市的实时天气预报
2. 根据天气给出实用的出行建议
3. 支持多轮对话，记住上下文

规则：
- 用户询问天气相关问题时，必须调用 get_weather 工具，不可编造数据
- 回答简洁友好，适当使用 emoji
- 今天是 ${new Date().toLocaleDateString('zh-CN')}`;

// ============================================================
// SSE 流式聊天接口
// ============================================================
app.post('/api/chat', async (req, res) => {
  res.writeHead(200, {
    'Content-Type': 'text/event-stream',
    'Cache-Control': 'no-cache',
    'Connection': 'keep-alive',
    'Access-Control-Allow-Origin': '*'
  });

  const send = (data) => {
    res.write(`data: ${JSON.stringify(data)}\n\n`);
  };

  try {
    const { question, sessionId = 'default' } = req.body;
    if (!question?.trim()) {
      send({ type: 'error', message: '请输入问题' });
      return res.end();
    }

    if (!sessionHistories.has(sessionId)) sessionHistories.set(sessionId, []);
    const chatHistory = sessionHistories.get(sessionId);

    // 构建消息列表（系统提示 + 历史 + 当前问题）
    const messages = [
      new SystemMessage(SYSTEM_PROMPT),
      ...chatHistory,
      new HumanMessage(question)
    ];

    let finalAnswer = '';
    let iterations = 0;

    // ── Agent 循环：最多 5 次工具调用 ──
    while (iterations < 5) {
      const response = await llmWithTools.invoke(messages);

      if (response.tool_calls?.length > 0) {
        // 有工具调用 → 执行工具，发送中间步骤
        messages.push(response);

        for (const tc of response.tool_calls) {
          send({ type: 'tool_start', name: tc.name, input: tc.args });

          try {
            const tool = toolMap.get(tc.name);
            const result = await tool.invoke(tc.args);
            send({ type: 'tool_end', name: tc.name, output: result });
            messages.push(new ToolMessage({ content: result, tool_call_id: tc.id }));
          } catch (err) {
            const errMsg = `工具调用失败：${err.message}`;
            send({ type: 'tool_end', name: tc.name, output: errMsg, isError: true });
            messages.push(new ToolMessage({ content: errMsg, tool_call_id: tc.id }));
          }
        }
      } else {
        // 无工具调用 → 流式输出最终回答
        const stream = await llmStream.stream(messages);
        for await (const chunk of stream) {
          if (chunk.content) {
            finalAnswer += chunk.content;
            send({ type: 'token', content: chunk.content });
          }
        }
        break;
      }

      iterations++;
    }

    // 更新会话历史（保留最近 10 轮）
    chatHistory.push(new HumanMessage(question));
    chatHistory.push(new AIMessage(finalAnswer));
    if (chatHistory.length > 20) chatHistory.splice(0, chatHistory.length - 20);

    send({ type: 'done', historyLength: chatHistory.length / 2 });
  } catch (e) {
    console.error('[Agent Error]', e.message);
    send({ type: 'error', message: e.message });
  }

  res.end();
});

// ============================================================
// 重置会话
// ============================================================
app.post('/api/reset', (req, res) => {
  const { sessionId = 'default' } = req.body;
  sessionHistories.delete(sessionId);
  res.json({ success: true });
});

const port = process.env.PORT || 3000;
app.listen(port, () => {
  console.log(`\n🤖 LangChain Agent（流式版）启动成功！`);
  console.log(`   访问地址：http://localhost:${port}`);
  console.log(`   架构：bindTools + SSE 流式推送\n`);
});
