import { openAIToAnthropicRequest, openAIToGeminiRequest, anthropicToOpenAI } from './wire.mjs';
import { isRecord } from './record.mjs';
function validArguments(value) {
    if (typeof value !== 'string') return isRecord(value);
    try {
        return isRecord(JSON.parse(value));
    } catch  {
        return false;
    }
}
const routes = new Map([
    [
        'openai-to-anthropic',
        openAIToAnthropicRequest
    ],
    [
        'openai-to-gemini',
        openAIToGeminiRequest
    ],
    [
        'anthropic-to-openai',
        anthropicToOpenAI
    ]
]);
export function convertRequest(route, model, input) {
    const convert = routes.get(route);
    if (!convert || typeof model !== 'string' || !model.trim()) {
        throw new Error('Choose a route and target model.');
    }
    model = model.trim();
    const body = {
        ...input
    };
    const roles = route.startsWith('anthropic') ? [
        'user',
        'assistant'
    ] : [
        'system',
        'developer',
        'user',
        'assistant',
        'tool'
    ];
    if (!Array.isArray(body?.messages) || !body.messages.length || !body.messages.every((m)=>roles.includes(m?.role) && (typeof m.content === 'string' || Array.isArray(m.content) || m.role === 'assistant' && m.tool_calls?.length))) {
        throw new Error('Expected a nonempty messages array with supported roles and content.');
    }
    if (Object.hasOwn(body, 'max_tokens') && (!Number.isSafeInteger(body.max_tokens) || body.max_tokens <= 0)) {
        throw new Error('Expected max_tokens to be a positive integer.');
    }
    if (route.startsWith('openai-') && body.messages.every((m)=>m.role === 'system' || m.role === 'developer')) {
        throw new Error('Expected at least one conversation turn besides system instructions.');
    }
    if (route.startsWith('openai-') && body.max_completion_tokens != null) {
        if (!Number.isSafeInteger(body.max_completion_tokens) || body.max_completion_tokens <= 0 || body.max_tokens != null && body.max_tokens !== body.max_completion_tokens) {
            throw new Error('Expected a positive max_completion_tokens without conflicting max_tokens.');
        }
        body.max_tokens = body.max_completion_tokens;
    }
    if (route.startsWith('openai-')) {
        const knownCallIds = new Set();
        const seenResultIds = new Set();
        for (const message of body.messages){
            if (message.role === 'assistant' && message.tool_calls != null) {
                if (!Array.isArray(message.tool_calls) || !message.tool_calls.every((call)=>validArguments(call?.function?.arguments))) {
                    throw new Error('Expected tool call arguments to be a JSON object.');
                }
                const batchIds = new Set();
                for (const call of message.tool_calls){
                    if (typeof call?.id !== 'string' || call.id.trim() === '') continue;
                    if (batchIds.has(call.id)) {
                        throw new Error('Duplicate assistant tool call ID in the same message.');
                    }
                    batchIds.add(call.id);
                    knownCallIds.add(call.id);
                }
            }
            if (route === 'openai-to-anthropic' && message.role === 'tool') {
                const id = message.tool_call_id;
                if (typeof id !== 'string' || id.trim() === '') {
                    throw new Error('Expected each tool result message to include a non-empty tool_call_id.');
                }
                if (!knownCallIds.has(id)) {
                    throw new Error('Tool result tool_call_id does not match a prior assistant tool call.');
                }
                if (seenResultIds.has(id)) {
                    throw new Error('Duplicate tool result for the same tool_call_id.');
                }
                seenResultIds.add(id);
            }
        }
    }
    if (route === 'openai-to-gemini') {
        const hasEmptyInlineImage = body.messages.some((m)=>Array.isArray(m.content) && m.content.some((part)=>{
                if (part?.type !== 'image_url') return false;
                const url = typeof part.image_url === 'string' ? part.image_url : part.image_url?.url;
                return typeof url === 'string' && /^data:[^;]+;base64,$/i.test(url);
            }));
        if (hasEmptyInlineImage) {
            throw new Error('Inline image data must not be empty.');
        }
        const hasRemoteImage = body.messages.some((m)=>Array.isArray(m.content) && m.content.some((part)=>{
                if (part?.type !== 'image_url') return false;
                const url = typeof part.image_url === 'string' ? part.image_url : part.image_url?.url;
                return typeof url === 'string' && !/^data:/i.test(url);
            }));
        if (hasRemoteImage) {
            throw new Error('Remote image URLs are not supported on the openai-to-gemini route; use an inline data: image.');
        }
    }
    return convert(body, model);
}
