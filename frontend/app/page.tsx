'use client';

import { useState } from 'react';
import { Chat } from './components/Chat';
import { FileUpload } from './components/FileUpload';
import { AgentFlow } from './components/AgentFlow';
import { MetricsPanel } from './components/MetricsPanel';
import { MessageSquare, Upload, Activity, BarChart3 } from 'lucide-react';

type TabKey = 'chat' | 'upload' | 'flow' | 'metrics';

export default function Home() {
  const [activeTab, setActiveTab] = useState<TabKey>('chat');
  const [conversationId, setConversationId] = useState<string | null>(null);

  const tabs: { key: TabKey; label: string; icon: React.ReactNode }[] = [
    { key: 'chat', label: 'Chat', icon: <MessageSquare size={18} /> },
    { key: 'upload', label: 'Documents', icon: <Upload size={18} /> },
    { key: 'flow', label: 'Agent Flow', icon: <Activity size={18} /> },
    { key: 'metrics', label: 'Metrics', icon: <BarChart3 size={18} /> },
  ];

  return (
    <div className="flex w-full h-full">
      {/* Sidebar */}
      <aside className="w-64 bg-white border-r border-gray-200 flex flex-col">
        <nav className="p-4 space-y-1">
          {tabs.map((tab) => (
            <button
              key={tab.key}
              onClick={() => setActiveTab(tab.key)}
              className={`w-full flex items-center gap-3 px-4 py-3 rounded-lg text-sm font-medium transition-colors ${
                activeTab === tab.key
                  ? 'bg-blue-50 text-blue-700'
                  : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900'
              }`}
            >
              {tab.icon}
              {tab.label}
            </button>
          ))}
        </nav>

        {/* Sidebar footer */}
        <div className="mt-auto p-4 border-t border-gray-100">
          <div className="text-xs text-gray-400 space-y-1">
            <p>Multi-Agent RAG v1.0</p>
            <p>Qdrant + Neo4j + ES</p>
            <p>BGE-Reranker Ready</p>
          </div>
        </div>
      </aside>

      {/* Main panel */}
      <div className="flex-1 flex flex-col overflow-hidden">
        {activeTab === 'chat' && (
          <Chat
            conversationId={conversationId}
            onConversationChange={setConversationId}
          />
        )}
        {activeTab === 'upload' && <FileUpload />}
        {activeTab === 'flow' && (
          <AgentFlow conversationId={conversationId} />
        )}
        {activeTab === 'metrics' && <MetricsPanel />}
      </div>
    </div>
  );
}
