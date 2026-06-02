'use client';

import React, { useState, useRef, useEffect, useCallback } from 'react';
import ReactMarkdown from 'react-markdown';
import { Send, Square, Sparkles, RotateCw, ChevronDown } from 'lucide-react';
import { v4 as uuidv4 } from 'uuid';
import { createChatStream, ChatRequest } from '../lib/api';

interface Message {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  metadata?: Record<string, any>;
  isStreaming?: boolean;
}

interface AgentStatus {
  event_type: string;
  agent_role?: string;
  content: string;
  metadata?: Record<string, any>;
}

interface ChatProps {
  conversationId: string | null;
  onConversationChange: (id: string) => void;
}

export function Chat({ conversationId, onConversationChange }: ChatProps) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [agentStatus, setAgentStatus] = useState<AgentStatus | null>(null);
  const [deepResearch, setDeepResearch] = useState(false);
  const [expertCount, setExpertCount] = useState(3);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // Auto-scroll to bottom
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, agentStatus]);

  const handleSend = useCallback(async () => {
    if (!input.trim() || isStreaming) return;

    const userMessage: Message = {
      id: uuidv4(),
      role: 'user',
      content: input.trim(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput('');
    setIsStreaming(true);
    setAgentStatus({ event_type: 'connecting', content: 'Connecting to agent workflow...' });

    // Create a placeholder for the assistant response
    const assistantId = uuidv4();
    const assistantMessage: Message = {
      id: assistantId,
      role: 'assistant',
      content: '',
      isStreaming: true,
    };
    setMessages((prev) => [...prev, assistantMessage]);

    const request: ChatRequest = {
      query: userMessage.content,
      conversation_id: conversationId,
      enable_deep_research: deepResearch,
      max_experts: expertCount,
    };

    try {
      const abortController = await createChatStream(
        request,
        // onEvent
        (event) => {
          setAgentStatus({
            event_type: event.event_type,
            agent_role: event.metadata?.agent_role,
            content: event.content,
            metadata: event.metadata,
          });

          // Update assistant message when we get final content
          if (event.event_type === 'done') {
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantId
                  ? {
                      ...msg,
                      content: event.content,
                      isStreaming: false,
                      metadata: event.metadata,
                    }
                  : msg
              )
            );
            setIsStreaming(false);
            setAgentStatus(null);
          }
        },
        // onError
        (error) => {
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantId
                ? {
                    ...msg,
                    content: `Error: ${error.message}. Please try again.`,
                    isStreaming: false,
                  }
                : msg
            )
          );
          setIsStreaming(false);
          setAgentStatus({ event_type: 'error', content: error.message });
        },
        // onComplete
        () => {
          setIsStreaming(false);
        }
      );

      abortRef.current = abortController;

      // Set conversation ID if new
      if (!conversationId) {
        onConversationChange(uuidv4());
      }
    } catch (error: any) {
      setIsStreaming(false);
      setAgentStatus({ event_type: 'error', content: error.message });
    }
  }, [input, isStreaming, conversationId, deepResearch, expertCount, onConversationChange]);

  const handleStop = () => {
    abortRef.current?.abort();
    setIsStreaming(false);
    setAgentStatus(null);
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="flex flex-col h-full">
      {/* Chat header */}
      <div className="px-6 py-3 border-b border-gray-200 bg-white flex items-center justify-between">
        <div className="flex items-center gap-4">
          <h2 className="font-semibold text-gray-800">RAG Chat</h2>
          <div className="flex items-center gap-2 text-xs">
            <label className="flex items-center gap-1 cursor-pointer">
              <input
                type="checkbox"
                checked={deepResearch}
                onChange={(e) => setDeepResearch(e.target.checked)}
                className="rounded"
              />
              Deep Research
            </label>
            <select
              value={expertCount}
              onChange={(e) => setExpertCount(Number(e.target.value))}
              className="border rounded px-1 py-0.5 text-xs"
            >
              {[1, 2, 3, 4, 5].map((n) => (
                <option key={n} value={n}>{n} Expert{n > 1 ? 's' : ''}</option>
              ))}
            </select>
          </div>
        </div>
        {messages.length > 0 && (
          <button
            onClick={() => setMessages([])}
            className="text-xs text-gray-400 hover:text-gray-600 flex items-center gap-1"
          >
            <RotateCw size={14} /> Clear
          </button>
        )}
      </div>

      {/* Agent status bar */}
      {agentStatus && (
        <div className={`px-4 py-2 text-sm border-b ${
          agentStatus.event_type === 'error'
            ? 'bg-red-50 text-red-700 border-red-200'
            : agentStatus.event_type === 'done'
            ? 'bg-green-50 text-green-700 border-green-200'
            : 'bg-blue-50 text-blue-700 border-blue-200'
        }`}>
          <div className="flex items-center gap-2">
            {agentStatus.event_type !== 'error' && agentStatus.event_type !== 'done' && (
              <Sparkles size={14} className="animate-pulse" />
            )}
            <span className="font-medium">
              {agentStatus.agent_role
                ? `${agentStatus.agent_role.toUpperCase()}`
                : agentStatus.event_type}
            </span>
            <span className="text-gray-500">— {agentStatus.content}</span>
            {agentStatus.metadata?.confidence !== undefined && (
              <span className="ml-auto text-xs font-medium">
                Confidence: {(agentStatus.metadata.confidence * 100).toFixed(0)}%
              </span>
            )}
          </div>
        </div>
      )}

      {/* Messages area */}
      <div className="flex-1 overflow-y-auto p-6 space-y-4">
        {messages.length === 0 && (
          <div className="flex items-center justify-center h-full">
            <div className="text-center max-w-md">
              <div className="w-16 h-16 bg-gradient-to-br from-blue-500 to-purple-600 rounded-2xl flex items-center justify-center mx-auto mb-4">
                <Sparkles size={28} className="text-white" />
              </div>
              <h3 className="text-lg font-semibold text-gray-700 mb-2">
                Multi-Agent RAG System
              </h3>
              <p className="text-sm text-gray-500 mb-4">
                Ask complex questions and get answers powered by a team of AI agents.
                Upload documents to expand the knowledge base.
              </p>
              <div className="grid grid-cols-2 gap-2 text-xs text-gray-400">
                <div className="border rounded-lg p-3 text-left hover:border-blue-200 cursor-pointer"
                     onClick={() => setInput('Explain the key concepts in my documents')}>
                  📄 Explain my documents
                </div>
                <div className="border rounded-lg p-3 text-left hover:border-blue-200 cursor-pointer"
                     onClick={() => setInput('Compare and contrast the main ideas')}>
                  🔍 Compare concepts
                </div>
                <div className="border rounded-lg p-3 text-left hover:border-blue-200 cursor-pointer"
                     onClick={() => setInput('What are the relationships between the key topics?')}>
                  🕸️ Find relationships
                </div>
                <div className="border rounded-lg p-3 text-left hover:border-blue-200 cursor-pointer"
                     onClick={() => setDeepResearch(true); setInput('Deep-dive into the most important aspects')}>
                  🔬 Deep research
                </div>
              </div>
            </div>
          </div>
        )}

        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
          >
            <div className={msg.role === 'user' ? 'message-user' : 'message-assistant'}>
              {msg.role === 'assistant' ? (
                <div className={msg.isStreaming ? 'streaming-cursor' : ''}>
                  {msg.content ? (
                    <ReactMarkdown>{msg.content}</ReactMarkdown>
                  ) : (
                    <div className="flex items-center gap-2 text-gray-400">
                      <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '0ms' }}></div>
                      <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '150ms' }}></div>
                      <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '300ms' }}></div>
                    </div>
                  )}
                </div>
              ) : (
                <p className="text-sm whitespace-pre-wrap">{msg.content}</p>
              )}
              {msg.metadata?.confidence !== undefined && !msg.isStreaming && (
                <div className="mt-2 pt-2 border-t border-gray-200 text-xs text-gray-400 flex items-center gap-3">
                  <span>Confidence: {(msg.metadata.confidence * 100).toFixed(0)}%</span>
                  {msg.metadata.citations?.length > 0 && (
                    <span>{msg.metadata.citations.length} citations</span>
                  )}
                  {msg.metadata.total_latency_ms && (
                    <span>{(msg.metadata.total_latency_ms / 1000).toFixed(1)}s</span>
                  )}
                </div>
              )}
            </div>
          </div>
        ))}

        <div ref={messagesEndRef} />
      </div>

      {/* Input area */}
      <div className="border-t border-gray-200 p-4 bg-white">
        <div className="flex items-end gap-3 max-w-4xl mx-auto">
          <div className="flex-1 relative">
            <input
              ref={inputRef}
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask a question about your documents..."
              disabled={isStreaming}
              className="w-full border border-gray-300 rounded-xl px-4 py-3 pr-12 text-sm
                         focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent
                         disabled:bg-gray-50 disabled:text-gray-400"
            />
            <span className="absolute right-3 top-1/2 -translate-y-1/2 text-xs text-gray-400">
              ↵
            </span>
          </div>
          {isStreaming ? (
            <button
              onClick={handleStop}
              className="bg-red-500 hover:bg-red-600 text-white rounded-xl px-4 py-3
                         flex items-center gap-2 transition-colors flex-shrink-0"
            >
              <Square size={16} fill="white" /> Stop
            </button>
          ) : (
            <button
              onClick={handleSend}
              disabled={!input.trim()}
              className="bg-blue-600 hover:bg-blue-700 disabled:bg-gray-300 text-white rounded-xl px-4 py-3
                         flex items-center gap-2 transition-colors flex-shrink-0"
            >
              <Send size={16} /> Send
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
