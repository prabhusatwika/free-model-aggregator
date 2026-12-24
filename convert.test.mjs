import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { geminiSSEToOpenAI, geminiToOpenAIResponse } from './lib/wire.ts';

function run(route, input) {
  return spawnSync(process.execPath, ['convert.ts', route, 'target'], {
    input: typeof input === 'string' ? input : JSON.stringify(input), encoding: 'utf8'
  });
}
const user = {role:'user', content:'Hi 🌍'};
const system = {role:'system', content:'Be brief'};
const chat = {messages:[system,user]};
test('OpenAI to Anthropic and back preserves system text and Unicode', () => {
  const result = run('openai-to-anthropic',chat);
  assert.equal(result.status,0,result.stderr);
  const request = JSON.parse(result.stdout);
  assert.equal(request.model,'target');
  assert.equal(request.system,system.content);
  const back = run('anthropic-to-openai',request);
  assert.equal(back.status,0,back.stderr);
  assert.deepEqual(JSON.parse(back.stdout).messages,chat.messages);
});
test('OpenAI and Anthropic preserve tool choices with tools present', () => {
  const tools = [{type:'function', function:{name:'hi', parameters:{type:'object', properties:{}}}}];
  for (const [openai, anthropic] of [
    ['none', {type:'none'}],
    ['required', {type:'any'}],
    [{type:'function', function:{name:'hi'}}, {type:'tool', name:'hi'}],
    [undefined, undefined],
  ]) {
    const forward = run('openai-to-anthropic', {...chat, tools, tool_choice:openai});
    assert.equal(forward.status, 0, forward.stderr);
    const request = JSON.parse(forward.stdout);
    assert.deepEqual(request.tool_choice, anthropic);
    assert.equal(request.tools[0].name, 'hi');
    const back = run('anthropic-to-openai', request);
    assert.equal(back.status, 0, back.stderr);
    assert.deepEqual(JSON.parse(back.stdout).tool_choice, openai);
  }
});
for (const route of ['openai-to-anthropic', 'openai-to-gemini']) {
  test(route + ' requires a conversation turn after separating system instructions', () => {
    for (const messages of [[system], [system, system], [{...system,role:'developer'}], [system,{...system,role:'developer'}]]) {
      const rejected = run(route, {messages});
      assert.equal(rejected.status, 1);
      assert.equal(rejected.stdout, '');
      assert.match(rejected.stderr, /conversation/i);
    }
    assert.equal(run(route, chat).status, 0);
    const image = {type:'image_url', image_url:{url:'data:image/png;base64,iVBORw0KGgo='}};
    const accepted = run(route, {messages:[system, {role:'user', content:[image]}]});
    assert.equal(accepted.status, 0, accepted.stderr);
    const body = JSON.parse(accepted.stdout);
    assert.equal((body.messages ?? body.contents).length, 1);
  });
}

for (const route of ['openai-to-anthropic', 'openai-to-gemini']) {
  test(route + ' recognizes uppercase DATA: and ;BASE64, prefixes', () => {
    const image = {type:'image_url', image_url:{url:'DATA:image/png;BASE64,iVBORw0KGgo='}};
    const accepted = run(route, {messages:[system, {role:'user', content:[image]}]});
    assert.equal(accepted.status, 0, accepted.stderr);
    const body = JSON.parse(accepted.stdout);
    const parts = body.messages ?? body.contents;
    assert.equal(parts.length, 1, 'should have one message/content');
    if (route === 'openai-to-anthropic') {
      const block = parts[0].content?.[0];
      assert.equal(block?.type, 'image');
      assert.equal(block?.source?.type, 'base64');
      assert.equal(block?.source?.media_type, 'image/png');
      assert.equal(block?.source?.data, 'iVBORw0KGgo=');
    } else {
      const part = parts[0].parts?.[0];
      assert.equal(part?.inlineData?.mimeType, 'image/png');
      assert.equal(part?.inlineData?.data, 'iVBORw0KGgo=');
    }
  });
}

test('Gemini receives user text', () => {
  const result = run('openai-to-gemini',chat);
  assert.equal(result.status,0,result.stderr);
  assert.equal(JSON.parse(result.stdout).contents[0].parts[0].text,user.content);
});
test('Gemini prompt blocks without candidates are content filters', () => {
  const blocked = {promptFeedback: {blockReason: 'SAFETY'}};
  const choice = geminiToOpenAIResponse(blocked, 'demo').choices[0];
  assert.equal(choice.finish_reason, 'content_filter');
  assert.equal(choice.message.content, '');
});
test('Gemini empty answers and feedback without a block still finish normally', () => {
  for (const body of [
    {candidates: [{content: {parts: [{text: ''}]}, finishReason: 'STOP'}]},
    {promptFeedback: {safetyRatings: []}},
    {promptFeedback: {blockReason: 'BLOCK_REASON_UNSPECIFIED'}},
  ]) {
    assert.equal(geminiToOpenAIResponse(body, 'demo').choices[0].finish_reason, 'stop');
  }
});
test('Gemini usage matches JSON on the final SSE chunk, including an explicit zero', async () => {
  const counts = {promptTokenCount: 4, candidatesTokenCount: 3, thoughtsTokenCount: 2};
  for (const [usageMetadata, total_tokens] of [
    [{...counts, totalTokenCount: 9}, 9],
    [{...counts, totalTokenCount: 12}, 12],
    [{...counts, totalTokenCount: 0}, 0],
    [{...counts, cachedContentTokenCount: 2, toolUsePromptTokenCount: 1}, 10],
  ]) {
    const expected = {prompt_tokens: 4, completion_tokens: 3, total_tokens};
    const frame = {usageMetadata};
    assert.deepEqual(geminiToOpenAIResponse(frame, 'demo').usage, expected);
    const wire = 'data: ' + JSON.stringify(frame) + '\n\n';
    const output = await Array.fromAsync(geminiSSEToOpenAI(new Response(wire).body, 'demo'));
    const events = output.join('').trim().split('\n\n');
    assert.equal(events.pop(), 'data: [DONE]');
    assert.deepEqual(JSON.parse(events.at(-1).slice('data: '.length)).usage, expected);
  }
});
test('Gemini snapshots replace counts without summing or dropping earlier fields', async () => {
  const snapshots = [
    {promptTokenCount: 4, candidatesTokenCount: 1, totalTokenCount: 5},
    {candidatesTokenCount: 3, thoughtsTokenCount: 2},
    {candidatesTokenCount: 3, thoughtsTokenCount: 2},
  ];
  const wire = snapshots.map(usageMetadata => 'data: ' + JSON.stringify({usageMetadata}) + '\n\n').join('');
  const output = await Array.fromAsync(geminiSSEToOpenAI(new Response(wire).body, 'demo'));
  const events = output.join('').trim().split('\n\n');
  assert.equal(events.pop(), 'data: [DONE]');
  const usage = events.map(e => JSON.parse(e.slice('data: '.length)).usage).filter(Boolean);
  assert.deepEqual(usage, [{prompt_tokens: 4, completion_tokens: 3, total_tokens: 9}]);
});
test('a streamed Gemini prompt block survives a trailing usage frame', async () => {
  const frames = [
    {candidates: [], promptFeedback: {blockReason: 'OTHER'}},
    {usageMetadata: {promptTokenCount: 4}},
  ];
  const stream = new Response(frames.map(body => `data: ${JSON.stringify(body)}\n\n`).join('')).body;
  const output = await Array.fromAsync(geminiSSEToOpenAI(stream, 'demo'));
  const events = output.join('').trim().split('\n\n');
  assert.equal(events.pop(), 'data: [DONE]');
  const chunk = JSON.parse(events.at(-1).slice('data: '.length));
  assert.equal(chunk.choices[0].finish_reason, 'content_filter');
  assert.equal(chunk.usage.prompt_tokens, 4);
});
test('a Gemini stream error after partial text surfaces the error instead of finishing normally', async () => {
  const frames = [
    {candidates: [{content: {parts: [{text: 'The answer is'}]}}]},
    {error: {code: 503, message: 'Overloaded', status: 'UNAVAILABLE'}},
  ];
  const stream = new Response(frames.map(body => `data: ${JSON.stringify(body)}\n\n`).join('')).body;
  const chunks = [];
  await assert.rejects(async () => {
    for await (const chunk of geminiSSEToOpenAI(stream, 'demo')) chunks.push(chunk);
  }, /Overloaded/);
  const events = chunks.join('').trim().split('\n\n');
  assert.ok(!events.includes('data: [DONE]'));
  assert.ok(events.every(e => !/"finish_reason":(?!null)/.test(e)));
  const errors = events.map(e => JSON.parse(e.slice('data: '.length))).filter(c => c.error !== undefined);
  assert.equal(errors.length, 1);
  assert.equal(errors[0].error.message, 'Overloaded');
  assert.match(chunks.join(''), /The answer is/);
});
test('a Gemini stream error on the first event emits no role chunk or normal ending', async () => {
  const body = 'data: ' + JSON.stringify({error: {code: 401, message: 'Invalid API key', status: 'UNAUTHENTICATED'}}) + '\n\n';
  const chunks = [];
  await assert.rejects(async () => {
    for await (const chunk of geminiSSEToOpenAI(new Response(body).body, 'demo')) chunks.push(chunk);
  }, /Invalid API key/);
  const events = chunks.join('').trim().split('\n\n');
  assert.equal(events.length, 1);
  assert.deepEqual(JSON.parse(events[0].slice('data: '.length)).error, {
    message: 'Invalid API key', type: 'api_error', code: '401',
  });
});
test('a Gemini stream with a null or non-object error field still finishes normally', async () => {
  const frames = [
    {error: null, candidates: [{content: {parts: [{text: 'fine'}]}}]},
    {error: 'transient', candidates: [{finishReason: 'STOP'}]},
  ];
  const stream = new Response(frames.map(body => `data: ${JSON.stringify(body)}\n\n`).join('')).body;
  const output = (await Array.fromAsync(geminiSSEToOpenAI(stream, 'demo'))).join('').trim().split('\n\n');
  assert.equal(output.pop(), 'data: [DONE]');
  assert.equal(JSON.parse(output.at(-1).slice('data: '.length)).choices[0].finish_reason, 'stop');
  assert.match(output.join(''), /fine/);
});
// [finishReason, parts, expected finish_reason]
const geminiText = { text: 'Hi' };
const geminiCall = { functionCall: { name: 'lookup', args: {} } };
const geminiFinishes = [
  ['STOP', [geminiCall], 'tool_calls'],
  ['STOP', [geminiText, geminiCall], 'tool_calls'],
  ['STOP', [geminiText], 'stop'],
  ['MAX_TOKENS', [geminiCall], 'length'],
  ['SAFETY', [geminiCall], 'content_filter'],
  ['RECITATION', [geminiCall], 'content_filter'],
  ['BLOCKLIST', [geminiCall], 'content_filter'],
  ['PROHIBITED_CONTENT', [geminiCall], 'content_filter'],
  ['OTHER', [geminiCall], 'stop'],
  [undefined, [geminiCall], 'stop'],
];

test('only an ordinary Gemini stop with function calls finishes as tool_calls', () => {
  for (const [finishReason, parts, expected] of geminiFinishes) {
    const choice = geminiToOpenAIResponse({ candidates: [{ finishReason, content: { parts } }] }, 'demo').choices[0];
    assert.equal(choice.finish_reason, expected, `${finishReason} with ${JSON.stringify(parts)}`);
  }
});

test('only an ordinary streamed Gemini stop with function calls finishes as tool_calls', async () => {
  const finishOf = async frames => {
    const body = frames.map(frame => `data: ${JSON.stringify(frame)}\n\n`).join('');
    const output = (await Array.fromAsync(geminiSSEToOpenAI(new Response(body).body, 'demo'))).join('').trim().split('\n\n');
    assert.equal(output.at(-1), 'data: [DONE]');
    return JSON.parse(output.at(-2).slice(6)).choices[0].finish_reason;
  };
  for (const [finishReason, parts, expected] of geminiFinishes) {
    const content = { candidates: [{ content: { parts } }] };
    const label = `${finishReason} with ${JSON.stringify(parts)}`;
    assert.equal(await finishOf([{ candidates: [{ finishReason, content: { parts } }] }]), expected, `one frame, ${label}`);
    assert.equal(await finishOf([content, { candidates: [{ finishReason }] }]), expected, `reason after the parts, ${label}`);
    assert.equal(await finishOf([{ candidates: [{ finishReason }] }, content]), expected, `reason before the parts, ${label}`);
  }
  // A second candidate that ends normally says nothing about the first one's call.
  for (const cutShort of [undefined, 'MAX_TOKENS', 'SAFETY']) {
    assert.equal(await finishOf([
      { candidates: [{ index: 0, finishReason: cutShort, content: { parts: [geminiCall] } }] },
      { candidates: [{ index: 1, finishReason: 'STOP', content: { parts: [geminiText] } }] },
    ]), 'stop', `${cutShort} for the call, STOP for another candidate`);
  }
});

test('Gemini matches parallel results by call ID, not response order', () => {
  const result = run('openai-to-gemini', {messages:[
    {role:'assistant', tool_calls:[
      {id:'call_1', type:'function', function:{name:'weather', arguments:'{}'}},
      {id:'call_2', type:'function', function:{name:'time', arguments:'{}'}},
    ]},
    {role:'tool', tool_call_id:'call_2', content:'12:00'},
    {role:'tool', tool_call_id:'call_1', content:'sunny'},
  ]});
  assert.equal(result.status,0,result.stderr);
  const [, second, first] = JSON.parse(result.stdout).contents;
  assert.deepEqual(second.parts[0].functionResponse, {name:'time', response:{result:'12:00'}});
  assert.deepEqual(first.parts[0].functionResponse, {name:'weather', response:{result:'sunny'}});
});
test('Gemini retains the fallback for unknown or missing call IDs', () => {
  const result = run('openai-to-gemini', {messages:[
    {role:'tool', tool_call_id:'unknown', content:'one'},
    {role:'tool', content:'two'},
  ]});
  assert.equal(result.status,0,result.stderr);
  const names = JSON.parse(result.stdout).contents.map(m => m.parts[0].functionResponse.name);
  assert.deepEqual(names,['unknown','tool']);
});
for (const [name,route,input] of [
  ['unknown route','bogus',chat],
  ['invalid JSON','openai-to-gemini','{"secret":'],
  ['empty messages','openai-to-anthropic',{messages:[]}],
  ['unsupported role','anthropic-to-openai',chat]
]) test(name, () => {
  const result = run(route,input);
  assert.equal(result.status,1);
  assert.equal(result.stdout,'');
  assert.doesNotMatch(result.stderr,/secret/);
});

test('completion limit survives both OpenAI conversions', () => {
  const input = {...chat, max_completion_tokens:42};
  const anthropic = run('openai-to-anthropic',input);
  const gemini = run('openai-to-gemini',input);
  assert.equal(JSON.parse(anthropic.stdout).max_tokens,42);
  assert.equal(JSON.parse(gemini.stdout).generationConfig.maxOutputTokens,42);
});
test('conflicting limits fail without emitting a request', () => {
  const result = run('openai-to-anthropic',{...chat,max_tokens:2,max_completion_tokens:3});
  assert.equal(result.status,1);
  assert.equal(result.stdout,'');
});

test('single stop string and stop array survive both OpenAI conversions', () => {
  const singleAnthropic = run('openai-to-anthropic', {...chat, stop: 'END'});
  assert.equal(singleAnthropic.status, 0, singleAnthropic.stderr);
  assert.deepEqual(JSON.parse(singleAnthropic.stdout).stop_sequences, ['END']);

  const singleGemini = run('openai-to-gemini', {...chat, stop: 'END'});
  assert.equal(singleGemini.status, 0, singleGemini.stderr);
  assert.deepEqual(JSON.parse(singleGemini.stdout).generationConfig.stopSequences, ['END']);

  const arrAnthropic = run('openai-to-anthropic', {...chat, stop: ['END', 'DONE']});
  assert.equal(arrAnthropic.status, 0, arrAnthropic.stderr);
  assert.deepEqual(JSON.parse(arrAnthropic.stdout).stop_sequences, ['END', 'DONE']);

  const arrGemini = run('openai-to-gemini', {...chat, stop: ['END', 'DONE']});
  assert.equal(arrGemini.status, 0, arrGemini.stderr);
  assert.deepEqual(JSON.parse(arrGemini.stdout).generationConfig.stopSequences, ['END', 'DONE']);
});
test('openai-to-gemini rejects remote image URLs without leaking them and keeps data URLs', () => {
  const remoteUrl = 'https://example.org/secret-path.png';
  const remote = run('openai-to-gemini', {
    messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url: remoteUrl } }] }],
  });
  assert.equal(remote.status, 1);
  assert.equal(remote.stdout, '');
  assert.doesNotMatch(remote.stderr, /secret-path|example\.org/);

  const mixed = run('openai-to-gemini', {
    messages: [{ role: 'user', content: [{ type: 'text', text: 'look' }, { type: 'image_url', image_url: { url: remoteUrl } }] }],
  });
  assert.equal(mixed.status, 1);
  assert.equal(mixed.stdout, '');

  const inline = run('openai-to-gemini', {
    messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,iVBORw0KGgo=' } }] }],
  });
  assert.equal(inline.status, 0, inline.stderr);
  assert.equal(JSON.parse(inline.stdout).contents[0].parts[0].inlineData.mimeType, 'image/png');
});
test('openai-to-gemini rejects empty inline image data', () => {
  const result = run('openai-to-gemini', {
    messages: [
      {
        role: 'user',
        content: [
          { type: 'text', text: 'Describe the image' },
          {
            type: 'image_url',
            image_url: {
              url: 'data:image/png;base64,',
            },
          },
        ],
      },
    ],
  });

  assert.equal(result.status, 1);
  assert.equal(result.stdout, '');
  assert.match(result.stderr, /empty.*image|image.*empty/i);
});
test('openai-to-gemini keeps the requested candidate count alongside temperature', () => {
  const result = run('openai-to-gemini', { ...chat, n: 3, temperature: 0.4 });
  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(JSON.parse(result.stdout).generationConfig, { candidateCount: 3, temperature: 0.4 });
});

test('only positive integer counts are forwarded, and only to Gemini', async () => {
  const { openAIToGeminiRequest, openAIToAnthropicRequest } = await import('./lib/wire.ts');
  for (const n of [undefined, null, 0, -1, 1.5, '3', true]) {
    const result = openAIToGeminiRequest({ ...chat, n }, 'target');
    assert.equal(result.generationConfig, undefined);
  }
  const anthropic = openAIToAnthropicRequest({ ...chat, n: 3 }, 'target');
  assert.deepEqual(anthropic, openAIToAnthropicRequest(chat, 'target'));
});

test('openai-to-gemini preserves seed and penalty controls including zero and omits unset', () => {
  const full = run('openai-to-gemini', {
    ...chat,
    max_tokens: 128,
    temperature: 0.4,
    top_p: 0.9,
    seed: 42,
    frequency_penalty: 0.3,
    presence_penalty: 0.2,
  });
  assert.equal(full.status, 0, full.stderr);
  assert.deepEqual(JSON.parse(full.stdout).generationConfig, {
    maxOutputTokens: 128,
    temperature: 0.4,
    topP: 0.9,
    seed: 42,
    frequencyPenalty: 0.3,
    presencePenalty: 0.2,
  });

  const zeros = run('openai-to-gemini', {
    ...chat,
    temperature: 0,
    seed: 0,
    frequency_penalty: 0,
    presence_penalty: 0,
  });
  assert.equal(zeros.status, 0, zeros.stderr);
  assert.deepEqual(JSON.parse(zeros.stdout).generationConfig, {
    temperature: 0,
    seed: 0,
    frequencyPenalty: 0,
    presencePenalty: 0,
  });

  const omitted = run('openai-to-gemini', chat);
  assert.equal(omitted.status, 0, omitted.stderr);
  assert.equal(JSON.parse(omitted.stdout).generationConfig, undefined);
});


test('developer role maps to system instructions in order across CLI and both adapters', () => {
  const input = {
    messages: [
      { role: 'system', content: 'System rule' },
      { role: 'developer', content: 'Be brief' },
      { role: 'user', content: 'Hello' },
    ],
  };
  const anthropic = run('openai-to-anthropic', input);
  assert.equal(anthropic.status, 0, anthropic.stderr);
  const aBody = JSON.parse(anthropic.stdout);
  assert.equal(aBody.system, 'System rule\nBe brief');
  assert.deepEqual(aBody.messages, [{ role: 'user', content: 'Hello' }]);

  const gemini = run('openai-to-gemini', input);
  assert.equal(gemini.status, 0, gemini.stderr);
  const gBody = JSON.parse(gemini.stdout);
  assert.deepEqual(gBody.systemInstruction.parts, [{ text: 'System rule' }, { text: 'Be brief' }]);
  assert.deepEqual(gBody.contents, [{ role: 'user', parts: [{ text: 'Hello' }] }]);
});


test('SSE readers deliver each event across split line endings and UTF-8', async t => {
  const { anthropicSSEToOpenAI, geminiSSEToOpenAI, anthropicEventsFromOpenAI } = await import('./lib/wire.ts');
  const encode = text => new TextEncoder().encode(text);
  for (const [read, payload] of [
    [anthropicSSEToOpenAI, text => ({type:'content_block_delta', index:0, delta:{type:'text_delta', text}})],
    [geminiSSEToOpenAI, text => ({candidates:[{content:{parts:[{text}]}}]})],
    [anthropicEventsFromOpenAI, content => ({choices:[{delta:{content}}]})],
  ]) {
    await t.test(read.name, async () => {
      const frame = text => 'data: ' + JSON.stringify(payload(text));
      const first = frame('ação');
      const second = frame('next');
      async function translate(chunks, nextFrame) {
        let output = '';
        const stream = new ReadableStream({
          pull(controller) {
            if (nextFrame && chunks[0] === nextFrame) assert.match(output, /ação/);
            if (chunks.length) controller.enqueue(chunks.shift());
            else {
              // EOF can hide a reader that held both events until the connection closed.
              assert.match(output, /ação.*next/s);
              controller.close();
            }
          },
        }, {highWaterMark: 0});
        for await (const event of read(stream, 'demo')) output += event;
        return output;
      }

      const lf = first + '\n\n' + second + '\n\n';
      const expected = await translate([encode(lf)]);
      const crlf = encode(lf.replaceAll('\n', '\r\n'));
      assert.equal(await translate([crlf]), expected);
      assert.equal(await translate(Array.from(crlf, byte => Uint8Array.of(byte))), expected);
      const next = encode(second + '\r\r');
      const split = [encode(first + '\r'), new Uint8Array(), encode('\n\r'), encode('\n'), next];
      assert.equal(await translate(split, next), expected);
    });
  }
});


test('Anthropic stream reports the same token total as JSON just before [DONE]', async () => {
  const { anthropicSSEToOpenAI, anthropicToOpenAIResponse } = await import('./lib/wire.ts');
  for (const [input_tokens, output_tokens, total_tokens] of [[12, 5, 17], [12, 0, 12], [undefined, 5, 5]]) {
    const events = [
      { type: 'message_start', message: { usage: { input_tokens } } },
      { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'hi' } },
      { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens } },
    ];
    const body = events.map(e => 'data: ' + JSON.stringify(e) + '\n\n').join('');
    let output = '';
    for await (const chunk of anthropicSSEToOpenAI(new Blob([body]).stream(), 'demo')) output += chunk;
    const frames = output.split('\n\n').filter(Boolean);
    assert.equal(frames.pop(), 'data: [DONE]');
    const chunks = frames.map(frame => JSON.parse(frame.slice(6)));
    const expected = anthropicToOpenAIResponse({ usage: { input_tokens, output_tokens } }, 'demo').usage;
    assert.equal(expected.total_tokens, total_tokens);
    assert.deepEqual(chunks.at(-1).usage, expected);
    assert.ok(chunks.slice(0, -1).every(chunk => !chunk.usage));
  }
});

test('Anthropic stream keeps argument fragments with their tool, not the text block', async () => {
  const { anthropicSSEToOpenAI } = await import('./lib/wire.ts');
  const start = (index, id) => ({
    type: 'content_block_start', index, content_block: { type: 'tool_use', id, name: 'lookup', input: {} },
  });
  const part = (index, partial_json) => ({
    type: 'content_block_delta', index, delta: { type: 'input_json_delta', partial_json },
  });
  const stop = index => ({ type: 'content_block_stop', index });
  const leading = [
    { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Looking up' } },
    stop(0),
  ];
  async function collect(events) {
    const body = events.map(e => 'data: ' + JSON.stringify(e) + '\n\n').join('');
    let output = '';
    for await (const chunk of anthropicSSEToOpenAI(new Blob([body]).stream(), 'demo')) output += chunk;
    const deltas = output.split('\n\n').filter(Boolean).map(frame => JSON.parse(frame.slice(6)).choices[0].delta);
    const calls = [];
    for (const { tool_calls } of deltas) {
      for (const call of tool_calls ?? []) {
        if (call.id) {
          assert.equal(call.index, calls.length, 'tool indexes must start at zero and advance once per call');
          calls.push({ id: call.id, name: call.function.name, args: '' });
        }
        calls[call.index].args += call.function.arguments;
      }
    }
    return { text: deltas.map(d => d.content ?? '').join(''), calls };
  }

  const first = { id: 'A', name: 'lookup', args: '{"n":1}' };
  const second = { id: 'B', name: 'lookup', args: '{"n":2}' };
  assert.deepEqual(await collect([
    ...leading, start(1, 'A'), part(1, '{"n":'), part(1, '1}'), stop(1),
    start(2, 'B'), part(2, '{"n":'), part(2, '2}'), stop(2),
  ]), { text: 'Looking up', calls: [first, second] });
  // A single current index would attach A's final fragment to B.
  assert.deepEqual(await collect([
    start(0, 'A'), part(0, '{"n":'), start(1, 'B'), part(1, second.args),
    part(0, '1}'), stop(0), stop(1),
  ]), { text: '', calls: [first, second] });
  assert.deepEqual(await collect([
    start(0, 'A'), part(undefined, first.args), stop(0),
    start(1, 'B'), part(0, 'late'), part(1, second.args), stop(1),
  ]), { text: '', calls: [first, second] });
});

test('anthropicEventsFromOpenAI stops at the first [DONE] sentinel', async () => {
  const { anthropicEventsFromOpenAI } = await import('./lib/wire.ts');
  const frame = (s) => 'data: ' + s + '\n\n';
  const text = (value) => frame(JSON.stringify({ choices: [{ delta: { content: value } }] }));
  const sameChunk = text('first') + frame('[DONE]') + text('late') + frame('[DONE]');
  const out1 = [];
  for await (const chunk of anthropicEventsFromOpenAI(new Response(sameChunk).body, 'demo')) {
    out1.push(chunk);
  }
  assert.match(out1.join(''), /first/);
  assert.doesNotMatch(out1.join(''), /late/);

  // Trailing chunk and open stream: generator terminates after first [DONE].
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode(text('first') + frame('[DONE]')));
      controller.enqueue(encoder.encode(text('later-chunk')));
      // intentionally keep stream open
    },
  });
  const out2 = [];
  for await (const chunk of anthropicEventsFromOpenAI(stream, 'demo')) {
    out2.push(chunk);
  }
  assert.match(out2.join(''), /first/);
  assert.doesNotMatch(out2.join(''), /later-chunk/);
});


for (const [route, getLimit, omittedLimit] of [
  ['openai-to-anthropic', output => output.max_tokens, 8192],
  ['openai-to-gemini', output => output.generationConfig?.maxOutputTokens, undefined],
  ['anthropic-to-openai', output => output.max_tokens, undefined],
]) {
  test(route + ' rejects invalid max_tokens without emitting a request', () => {
    for (const limit of [-2, 0, 1.5, '42', null, Number.MAX_SAFE_INTEGER + 1]) {
      const result = run(route, {messages:[user], max_tokens:limit});
      assert.equal(result.status, 1, JSON.stringify(limit));
      assert.equal(result.stdout, '');
      assert.match(result.stderr, /max_tokens/);
    }
  });

  test(route + ' accepts a positive or omitted max_tokens', () => {
    const positive = run(route, {messages:[user], max_tokens:42});
    assert.equal(positive.status, 0, positive.stderr);
    assert.equal(getLimit(JSON.parse(positive.stdout)), 42);

    const omitted = run(route, {messages:[user]});
    assert.equal(omitted.status, 0, omitted.stderr);
    assert.equal(getLimit(JSON.parse(omitted.stdout)), omittedLimit);
  });
}


for (const route of ['openai-to-anthropic', 'openai-to-gemini']) {
  test(route + ' validates every function argument object without echoing input', () => {
    const call = (id, args) => ({id, type:'function', function:{name:'lookup', arguments:args}});
    const convert = args => run(route, {messages:[
      {role:'assistant', tool_calls:[call('one', '{}'), call('two', args)]}
    ]});
    for (const bad of ['{private-marker', '["private-marker"]', 'null', '5', '"private-marker"', '']) {
      const result = convert(bad);
      assert.equal(result.status, 1);
      assert.equal(result.stdout, '');
      assert.match(result.stderr, /arguments.*object/i);
      assert.doesNotMatch(result.stderr, /private-marker/);
    }
    for (const args of ['{}', '{"term":"demo"}', {term:'demo'}]) {
      const result = convert(args);
      assert.equal(result.status, 0, result.stderr);
      const body = JSON.parse(result.stdout);
      const actual = body.messages?.[0].content[1].input ?? body.contents[0].parts[1].functionCall.args;
      assert.deepEqual(actual, typeof args === 'string' ? JSON.parse(args) : args);
    }
  });
}

test('sseTextStream releases upstream generator on cancel and normal completion', async () => {
  const { sseTextStream } = await import('./lib/wire.ts');
  let cleanups = 0;
  async function* infinite() {
    try {
      while (true) yield 'event';
    } finally {
      cleanups += 1;
    }
  }
  const reader = sseTextStream(infinite()).getReader();
  const first = await reader.read();
  assert.equal(first.done, false);
  await reader.cancel();
  await reader.cancel();
  assert.equal(cleanups, 1);

  // Normal completion also closes cleanly without double cleanup
  let finiteCleanups = 0;
  async function* finite() {
    try {
      yield 'one';
    } finally {
      finiteCleanups += 1;
    }
  }
  const r2 = sseTextStream(finite()).getReader();
  assert.equal((await r2.read()).done, false);
  assert.equal((await r2.read()).done, true);
  await r2.cancel();
  assert.equal(finiteCleanups, 1);
});

test('geminiToOpenAIResponse and geminiSSEToOpenAI preserve supplied functionCall IDs without collisions', async () => {
  const { geminiToOpenAIResponse, geminiSSEToOpenAI } = await import('./lib/wire.ts');
  const payload = {
    candidates: [{
      content: {
        parts: [
          { functionCall: { id: 'provider_42', name: 'lookup', args: {} } },
          { functionCall: { id: 'call_0', name: 'other', args: {} } },
          { functionCall: { name: 'missing', args: {} } },
          { functionCall: { id: '  ', name: 'blank', args: {} } },
        ],
      },
    }],
  };
  const res = geminiToOpenAIResponse(payload, 'demo');
  assert.deepEqual(
    res.choices[0].message.tool_calls.map(c => c.id),
    ['provider_42', 'call_0', 'call_1', 'call_2'],
  );

  const sseBody = 'data: ' + JSON.stringify(payload) + '\n\n';
  const chunks = [];
  for await (const c of geminiSSEToOpenAI(new Response(sseBody).body, 'demo')) chunks.push(c);
  const sseIds = chunks
    .join('')
    .split('\n')
    .filter(l => l.startsWith('data: {'))
    .map(l => JSON.parse(l.slice(6)))
    .flatMap(j => j.choices?.[0]?.delta?.tool_calls ?? [])
    .map(tc => tc.id);
  assert.deepEqual(sseIds, ['provider_42', 'call_0', 'call_1', 'call_2']);
});

test('anthropicEventsFromOpenAI retains late, early, and absent prompt usage', async () => {
  const { anthropicEventsFromOpenAI } = await import('./lib/wire.ts');
  const frame = s => 'data: ' + s + '\n\n';
  const collect = async body => {
    const out = [];
    for await (const chunk of anthropicEventsFromOpenAI(new Response(body).body, 'demo')) out.push(chunk);
    return out
      .join('')
      .split('\n\n')
      .filter(Boolean)
      .map(block => {
        const lines = block.split('\n');
        const event = lines.find(l => l.startsWith('event: '))?.slice(7);
        const data = JSON.parse(lines.find(l => l.startsWith('data: ')).slice(6));
        return { event, data };
      });
  };

  // Late usage chunk after text
  const late = await collect(
    frame(JSON.stringify({ choices: [{ delta: { content: 'hi' } }] })) +
    frame(JSON.stringify({ choices: [], usage: { prompt_tokens: 12, completion_tokens: 3 } })) +
    frame('[DONE]'),
  );
  assert.deepEqual(late.find(e => e.event === 'message_delta').data.usage, { input_tokens: 12, output_tokens: 3 });

  // Early usage before first content chunk
  const early = await collect(
    frame(JSON.stringify({ choices: [], usage: { prompt_tokens: 7, completion_tokens: 0 } })) +
    frame(JSON.stringify({ choices: [{ delta: { content: 'ok' } }] })) +
    frame('[DONE]'),
  );
  assert.equal(early.find(e => e.event === 'message_start').data.message.usage.input_tokens, 7);
  assert.deepEqual(early.find(e => e.event === 'message_delta').data.usage, { input_tokens: 7, output_tokens: 0 });

  // Absent usage defaults to zeroes
  const absent = await collect(
    frame(JSON.stringify({ choices: [{ delta: { content: 'x' } }] })) +
    frame('[DONE]'),
  );
  assert.deepEqual(absent.find(e => e.event === 'message_delta').data.usage, { input_tokens: 0, output_tokens: 0 });
});

test('parallel_tool_calls=false and disable_parallel_tool_use round-trip across Anthropic conversions', async () => {
  const { openAIToAnthropicRequest, anthropicToOpenAI } = await import('./lib/wire.ts');
  const tool = { type: 'function', function: { name: 'lookup', parameters: { type: 'object', properties: {} } } };
  const req = openAIToAnthropicRequest({
    messages: [user],
    tools: [tool],
    parallel_tool_calls: false,
    tool_choice: 'required',
  }, 'demo');
  assert.deepEqual(req.tool_choice, { type: 'any', disable_parallel_tool_use: true });

  const named = openAIToAnthropicRequest({
    messages: [user],
    tools: [tool],
    parallel_tool_calls: false,
    tool_choice: { type: 'function', function: { name: 'lookup' } },
  }, 'demo');
  assert.deepEqual(named.tool_choice, { type: 'tool', name: 'lookup', disable_parallel_tool_use: true });

  const implicit = openAIToAnthropicRequest({
    messages: [user],
    tools: [tool],
    parallel_tool_calls: false,
  }, 'demo');
  assert.deepEqual(implicit.tool_choice, { type: 'auto', disable_parallel_tool_use: true });

  // Absent setting leaves tool_choice unchanged
  const unset = openAIToAnthropicRequest({ messages: [user], tools: [tool] }, 'demo');
  assert.equal(unset.tool_choice, undefined);

  // Reverse conversion
  const rev = anthropicToOpenAI({
    messages: [user],
    tool_choice: { type: 'any', disable_parallel_tool_use: true },
  }, 'demo');
  assert.equal(rev.tool_choice, 'required');
  assert.equal(rev.parallel_tool_calls, false);

  const revUnset = anthropicToOpenAI({
    messages: [user],
    tool_choice: { type: 'any' },
  }, 'demo');
  assert.equal(revUnset.parallel_tool_calls, undefined);
});

test('OpenAI requests reject duplicate call IDs within one assistant message', async () => {
  const { convertRequest } = await import('./lib/convert.ts');
  const call = (id, name) => ({ id, type: 'function', function: { name, arguments: '{}' } });
  const first = call('same', 'weather');
  const second = call('same', 'clock');
  const result = { role: 'tool', tool_call_id: 'same', content: 'sunny' };
  for (const route of ['openai-to-anthropic', 'openai-to-gemini']) {
    const batch = { role: 'assistant', tool_calls: [first, second] };
    for (const messages of [[batch], [batch, result]]) {
      assert.throws(() => convertRequest(route, 'target', { messages }), /duplicate assistant tool call id/i);
    }
    // A later assistant message starts a new batch.
    assert.doesNotThrow(() => convertRequest(route, 'target', { messages: [
      { role: 'assistant', tool_calls: [first] }, result, user,
      { role: 'assistant', tool_calls: [second] },
    ] }));
  }
});

test('openai-to-anthropic rejects missing, unknown, and duplicate tool_call_id without leaking content', () => {
  const secret = 'private-tool-result-42';
  const calls = [
    { id: 'c1', type: 'function', function: { name: 'a', arguments: '{}' } },
    { id: 'c2', type: 'function', function: { name: 'b', arguments: '{}' } },
  ];
  // Missing tool_call_id
  const missing = run('openai-to-anthropic', { messages: [{ role: 'tool', content: secret }] });
  assert.equal(missing.status, 1);
  assert.equal(missing.stdout, '');
  assert.match(missing.stderr, /tool_call_id/);
  assert.doesNotMatch(missing.stderr, /private-tool-result-42/);

  // Unknown tool_call_id
  const unknown = run('openai-to-anthropic', {
    messages: [{ role: 'assistant', tool_calls: calls }, { role: 'tool', tool_call_id: 'nope', content: secret }],
  });
  assert.equal(unknown.status, 1);
  assert.equal(unknown.stdout, '');
  assert.match(unknown.stderr, /does not match/i);
  assert.doesNotMatch(unknown.stderr, /private-tool-result-42/);

  // Duplicate tool_call_id
  const dup = run('openai-to-anthropic', {
    messages: [
      { role: 'assistant', tool_calls: calls },
      { role: 'tool', tool_call_id: 'c1', content: secret },
      { role: 'tool', tool_call_id: 'c1', content: secret },
    ],
  });
  assert.equal(dup.status, 1);
  assert.equal(dup.stdout, '');
  assert.match(dup.stderr, /duplicate/i);
  assert.doesNotMatch(dup.stderr, /private-tool-result-42/);

  // Valid parallel results in reverse order succeed
  const ok = run('openai-to-anthropic', {
    messages: [
      { role: 'assistant', tool_calls: calls },
      { role: 'tool', tool_call_id: 'c2', content: 'two' },
      { role: 'tool', tool_call_id: 'c1', content: 'one' },
    ],
  });
  assert.equal(ok.status, 0, ok.stderr);
  const out = JSON.parse(ok.stdout);
  assert.deepEqual(
    out.messages.slice(1).map(m => m.content[0].tool_use_id),
    ['c2', 'c1'],
  );
});

test('convertRequest validates and trims the target model on every route', async () => {
  const { convertRequest } = await import('./lib/convert.ts');
  const input = { messages: [{ role: 'user', content: 'hi' }] };
  const routes = ['openai-to-anthropic', 'openai-to-gemini', 'anthropic-to-openai'];
  for (const route of routes) {
    for (const model of [123, null, undefined, {}, ['demo'], '', '   ']) {
      assert.throws(
        () => convertRequest(route, model, input),
        { message: 'Choose a route and target model.' },
        `${route} with model ${JSON.stringify(model)}`,
      );
    }
    const padded = convertRequest(route, '  demo model  ', input);
    const valid = convertRequest(route, 'vendor/demo:latest', input);
    // Gemini requests carry the model in the URL, not in the body.
    if (route === 'openai-to-gemini') {
      assert.equal(padded.model, undefined, route);
    } else {
      assert.equal(padded.model, 'demo model', route);
      assert.equal(valid.model, 'vendor/demo:latest', route);
    }
  }
});

test('non-finite sampling parameters (NaN / Infinity) are omitted across request converters', async () => {
  const { anthropicToOpenAI, openAIToAnthropicRequest, openAIToGeminiRequest } = await import('./lib/wire.ts');

  const anthropicOut = openAIToAnthropicRequest(
    { messages: [{ role: 'user', content: 'hi' }], temperature: Number.NaN, top_p: Infinity },
    'claude-test',
  );
  assert.equal('temperature' in anthropicOut, false);
  assert.equal('top_p' in anthropicOut, false);

  const geminiOut = openAIToGeminiRequest(
    {
      messages: [{ role: 'user', content: 'hi' }],
      temperature: Number.NaN,
      top_p: -Infinity,
      seed: Infinity,
      frequency_penalty: Number.NaN,
      presence_penalty: Infinity,
    },
    'gemini-test',
  );
  assert.equal(geminiOut.generationConfig, undefined);

  const openAIOut = anthropicToOpenAI({
    model: 'claude-test',
    messages: [{ role: 'user', content: 'hi' }],
    temperature: Number.NaN,
    top_p: Infinity,
  });
  assert.equal('temperature' in openAIOut, false);
  assert.equal('top_p' in openAIOut, false);
});
