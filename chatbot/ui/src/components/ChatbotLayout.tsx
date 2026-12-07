import { useRef, useState } from 'react'
import { getCsvDownloadUrl, postEvaluateCsv } from '../api'
import type { CsvBatchEvaluationResponse } from '../types'
import type { ChatMessage } from './ChatTypes'
import { ChatWindow } from './ChatWindow'
import './ChatbotLayout.css'

function nowTime() {
  return new Date().toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function ChatbotLayout() {
  const [messages, setMessages] = useState<ChatMessage[]>(() => [
    {
      id: 'welcome',
      sender: 'bot',
      text:
        'Welcome to the productivity assistant. Upload a CSV file with your teams\' recent daily records (at least five earlier working days per team). For each team I will estimate the risk that productivity falls below its recent level at the next working day, show the focus areas behind the signal, and propose actions for the manager to review. This is decision support, not a final judgment.',
      timestamp: nowTime(),
    },
  ])
  const [inputText, setInputText] = useState('')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const handleUploadAndEvaluate = async () => {
    if (!selectedFile) {
      setError('Please attach a CSV file first.')
      return
    }

    setError(null)
    setLoading(true)
    const userText =
      inputText.trim() ||
      `Please evaluate uploaded CSV file: ${selectedFile.name}`
    setMessages((prev) => [
      ...prev,
      {
        id: `user-${Date.now()}`,
        sender: 'user',
        text: userText,
        timestamp: nowTime(),
      },
      {
        id: `bot-loading-${Date.now()}`,
        sender: 'bot',
        text: 'Analyzing the uploaded team records and notifying team leads and managers...',
        timestamp: nowTime(),
      },
    ])

    try {
      const result: CsvBatchEvaluationResponse = await postEvaluateCsv(
        selectedFile,
      )

      setMessages((prev) => {
        const withoutLast = prev.slice(0, -1)
        const flagged = result.teams.filter((t) => t.will_decline).length
        const summaryText = `Read ${result.total_rows} daily record(s) and evaluated ${result.teams_evaluated} team(s)${result.teams_failed ? ` (${result.teams_failed} could not be evaluated)` : ''}. ${flagged} team(s) flagged for a possible decline at the next working day.`

        const details = (
          <div className="bot-details">

            <div className="bot-section table-scroll">
              <table className="result-table">
                <thead>
                  <tr>
                    <th>Team</th>
                    <th>Latest day</th>
                    <th>Productivity vs 30-day baseline</th>
                    <th>Decline risk next day</th>
                    <th>Probability</th>
                    <th>Focus areas</th>
                    <th>Recommended actions</th>
                  </tr>
                </thead>
                <tbody>
                  {result.teams.map((t) => (
                    <tr key={t.team_id} className={t.will_decline ? 'row-risk' : ''}>
                      <td>{t.team_id}</td>
                      <td>{t.last_record_date ?? '-'}</td>
                      <td>
                        {t.actual_productivity == null || t.baseline == null
                          ? '-'
                          : `${t.actual_productivity.toFixed(2)} vs ${t.baseline.toFixed(2)}`}
                      </td>
                      <td>
                        {t.will_decline == null ? '-' : (
                          <span className={t.will_decline ? 'badge badge-risk' : 'badge badge-ok'}>
                            {t.will_decline ? 'Yes' : 'No'}
                          </span>
                        )}
                      </td>
                      <td>
                        {t.decline_probability == null
                          ? '-'
                          : `${Math.round(t.decline_probability * 100)}%`}
                      </td>
                      <td>
                        {t.focus_areas.length ? (
                          <ul className="focus-list">
                            {t.focus_areas.map((f, i) => (
                              <li key={`${t.team_id}-f-${i}`}>{f}</li>
                            ))}
                          </ul>
                        ) : '-'}
                      </td>
                      <td>
                        {t.status === 'error'
                          ? `Not evaluated: ${t.error || 'processing failed'}`
                          : (
                              <ol className="recommended-actions-list">
                                {t.recommended_actions.map((action, idx) => (
                                  <li key={`${t.team_id}-action-${idx}`}>{action}</li>
                                ))}
                              </ol>
                            )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="bot-section">
              <a
                className="download-link"
                href={getCsvDownloadUrl(result.download_url)}
                target="_blank"
                rel="noreferrer"
              >
                Download team results (CSV)
              </a>
            </div>
          </div>
        )

        return [
          ...withoutLast,
          {
            id: `bot-summary-${Date.now()}`,
            sender: 'bot',
            text: summaryText,
            details,
            timestamp: nowTime(),
          },
        ]
      })
    } catch (e) {
      console.error(e)
      setError(
        e instanceof Error
          ? e.message
          : 'Unexpected error while contacting the backend.',
      )
      setMessages((prev) => [
        ...prev,
        {
          id: `bot-error-${Date.now()}`,
          sender: 'bot',
          text:
            'I was not able to process the file. Please check that the backend is running and that the CSV has the required columns (see the sample file).',
          timestamp: nowTime(),
        },
      ])
    } finally {
      setLoading(false)
      setInputText('')
      setSelectedFile(null)
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  return (
    <div className="app-root">
      <header className="app-header">
        <h1>Proactive Productivity Chatbot</h1>
        <p>
          Decision-support assistant that flags production teams at risk of a productivity decline at their next working day.
        </p>
      </header>
      <main className="app-main">
        <section className="chat-section">
          <ChatWindow messages={messages} />
        </section>
      </main>
      <footer className="chat-composer">
        <button
          type="button"
          className="attach-button"
          onClick={() => fileInputRef.current?.click()}
          disabled={loading}
          aria-label="Attach CSV file"
          title="Attach CSV"
        >
          📎
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept=".csv,text/csv"
          className="hidden-file-input"
          onChange={(e) => {
            const file = e.target.files?.[0] || null
            setSelectedFile(file)
          }}
        />
        <input
          className="composer-input"
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          placeholder="Add an optional note and attach a CSV of recent daily team records..."
          disabled={loading}
        />
        <button
          type="button"
          className="send-button"
          onClick={handleUploadAndEvaluate}
          disabled={loading}
        >
          {loading ? 'Processing...' : 'Evaluate teams'}
        </button>
      </footer>
      {selectedFile && (
        <div className="selected-file-banner">Attached: {selectedFile.name}</div>
      )}
      {error && <p className="error-text">{error}</p>}
    </div>
  )
}

