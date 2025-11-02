package models

import (
	"time"
)

// UserSession хранит информацию о сессии пользователя
type UserSession struct {
	UserID     int64     // ID пользователя в Telegram
	Characters []string  // Список активных персонажей
	LastActive time.Time // Время последней активности
}

// Message представляет одно сообщение в диалоге
type Message struct {
	Role    string `json:"role"`    // "user" или "assistant"
	Content string `json:"content"` // Текст сообщения
}

// MemoryRecord представляет запись в памяти Pinecone
type MemoryRecord struct {
	ID     string    `json:"id"`      // Уникальный идентификатор записи
	UserID int64     `json:"user_id"` // ID пользователя
	Text   string    `json:"text"`    // Текст записи
	Vector []float32 `json:"vector"`  // Векторное представление текста
	Type   string    `json:"type"`    // Тип записи: "dialogue", "user_fact", "preference"
}

// UserFact представляет предзагруженный факт о пользователе
type UserFact struct {
	Category   string `json:"category"`   // Категория: "personal", "work", "preferences", "goals"
	Fact       string `json:"fact"`       // Сам факт
	Importance int    `json:"importance"` // Важность от 1 до 10
}

// CharacterResponse представляет ответ одного персонажа
type CharacterResponse struct {
	Character string `json:"character"` // Имя персонажа
	Response  string `json:"response"`  // Ответ персонажа
}
