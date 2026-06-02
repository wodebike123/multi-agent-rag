'use client';

import React, { useState, useCallback, useEffect } from 'react';
import { Upload, FileText, CheckCircle, XCircle, Loader2, Trash2 } from 'lucide-react';
import { uploadDocument, listDocuments, deleteDocument, DocumentUploadResponse } from '../lib/api';

interface UploadedDoc {
  document_id: string;
  filename: string;
  format: string;
  chunk_count: number;
  status: string;
  processing_time_ms: number;
  entities_extracted: number;
  relations_extracted: number;
}

export function FileUpload() {
  const [isDragging, setIsDragging] = useState(false);
  const [files, setFiles] = useState<File[]>([]);
  const [uploadedDocs, setUploadedDocs] = useState<UploadedDoc[]>([]);
  const [uploading, setUploading] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);

  // Load existing documents
  useEffect(() => {
    loadDocuments();
  }, []);

  const loadDocuments = async () => {
    try {
      const data = await listDocuments();
      setUploadedDocs(data.documents || []);
    } catch {
      // Backend may not be available
    }
  };

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const droppedFiles = Array.from(e.dataTransfer.files);
    setFiles((prev) => [...prev, ...droppedFiles]);
  }, []);

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      setFiles((prev) => [...prev, ...Array.from(e.target.files!)]);
    }
  };

  const handleUpload = async (file: File) => {
    const key = file.name + file.size;
    setUploading((prev) => [...prev, key]);
    setError(null);

    try {
      const result = await uploadDocument(file);
      setUploadedDocs((prev) => [
        { ...result, filename: file.name },
        ...prev,
      ]);
      setFiles((prev) => prev.filter((f) => f.name + f.size !== key));
    } catch (err: any) {
      setError(err.message || 'Upload failed');
    } finally {
      setUploading((prev) => prev.filter((k) => k !== key));
    }
  };

  const handleDelete = async (docId: string) => {
    try {
      await deleteDocument(docId);
      setUploadedDocs((prev) => prev.filter((d) => d.document_id !== docId));
    } catch (err: any) {
      setError(err.message);
    }
  };

  const handleUploadAll = () => {
    files.forEach((file) => handleUpload(file));
  };

  return (
    <div className="flex flex-col h-full overflow-y-auto p-6">
      <h2 className="text-lg font-semibold text-gray-800 mb-4">Document Management</h2>

      {/* Upload zone */}
      <div
        className={`upload-zone mb-6 ${isDragging ? 'dragging' : ''}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => document.getElementById('file-input')?.click()}
      >
        <input
          id="file-input"
          type="file"
          multiple
          onChange={handleFileSelect}
          className="hidden"
          accept=".pdf,.docx,.txt,.md,.html,.pptx,.xlsx,.csv"
        />
        <Upload size={40} className="mx-auto mb-3 text-gray-400" />
        <p className="text-sm font-medium text-gray-600">
          Drop documents here or click to browse
        </p>
        <p className="text-xs text-gray-400 mt-1">
          Supports PDF, DOCX, Markdown, HTML, PPTX, XLSX, CSV
        </p>
      </div>

      {/* Error */}
      {error && (
        <div className="bg-red-50 text-red-700 px-4 py-3 rounded-lg text-sm mb-4 flex items-center justify-between">
          <span>{error}</span>
          <button onClick={() => setError(null)}>
            <XCircle size={16} />
          </button>
        </div>
      )}

      {/* Pending files */}
      {files.length > 0 && (
        <div className="mb-6">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-sm font-medium text-gray-700">
              Pending Uploads ({files.length})
            </h3>
            <button
              onClick={handleUploadAll}
              className="text-sm text-blue-600 hover:text-blue-700 font-medium"
            >
              Upload All
            </button>
          </div>
          <div className="space-y-2">
            {files.map((file) => {
              const key = file.name + file.size;
              const isUploading = uploading.includes(key);
              return (
                <div
                  key={key}
                  className="flex items-center justify-between bg-gray-50 rounded-lg px-4 py-3"
                >
                  <div className="flex items-center gap-3">
                    <FileText size={18} className="text-gray-400" />
                    <div>
                      <p className="text-sm font-medium text-gray-700">{file.name}</p>
                      <p className="text-xs text-gray-400">
                        {(file.size / 1024).toFixed(1)} KB
                      </p>
                    </div>
                  </div>
                  {isUploading ? (
                    <Loader2 size={18} className="animate-spin text-blue-500" />
                  ) : (
                    <button
                      onClick={() => handleUpload(file)}
                      className="text-blue-600 hover:text-blue-700 text-sm"
                    >
                      Upload
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Uploaded documents */}
      <div>
        <h3 className="text-sm font-medium text-gray-700 mb-2">
          Processed Documents ({uploadedDocs.length})
        </h3>
        {uploadedDocs.length === 0 ? (
          <p className="text-sm text-gray-400 text-center py-8">
            No documents uploaded yet. Upload documents to build your knowledge base.
          </p>
        ) : (
          <div className="space-y-2">
            {uploadedDocs.map((doc) => (
              <div
                key={doc.document_id}
                className="flex items-center justify-between bg-white border border-gray-200 rounded-lg px-4 py-3"
              >
                <div className="flex items-center gap-3">
                  <CheckCircle size={18} className="text-green-500" />
                  <div>
                    <p className="text-sm font-medium text-gray-700">{doc.filename}</p>
                    <p className="text-xs text-gray-400">
                      {doc.chunk_count} chunks · {doc.entities_extracted} entities ·{' '}
                      {doc.relations_extracted} relations ·{' '}
                      {(doc.processing_time_ms / 1000).toFixed(1)}s
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-xs px-2 py-1 bg-gray-100 rounded-full text-gray-500 uppercase">
                    {doc.format}
                  </span>
                  <button
                    onClick={() => handleDelete(doc.document_id)}
                    className="text-gray-400 hover:text-red-500 transition-colors"
                  >
                    <Trash2 size={16} />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
