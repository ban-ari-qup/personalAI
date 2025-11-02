package clients

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/pinecone-io/go-pinecone/v4/pinecone"
)

// MemoryRecord - структура для работы с памятью
type MemoryRecord struct {
	ID     string
	UserID int64
	Vector []float32
	Text   string
}

// PineconeClient обертка для работы с Pinecone
type PineconeClient struct {
	client *pinecone.Client
	index  *pinecone.Index
}

// NewPineconeClient создает новый клиент Pinecone
func NewPineconeClient(apiKey, environment, indexName string) (*PineconeClient, error) {
	ctx := context.Background()

	// Создаем клиент в соответствии с официальным примером
	pc, err := pinecone.NewClient(pinecone.NewClientParams{
		ApiKey: apiKey,
	})
	if err != nil {
		return nil, fmt.Errorf("ошибка создания клиента Pinecone: %w", err)
	}

	// Получаем индекс (предполагаем, что он уже создан)
	index, err := pc.CreateIndexForModel(ctx, &pinecone.CreateIndexForModelRequest{
		Name:   indexName,
		Cloud:  pinecone.Aws,
		Region: "us-east-1",
		Embed: pinecone.CreateIndexForModelEmbed{
			Model:    "text-embedding-3-large",
			FieldMap: map[string]interface{}{"text": "chunk_text"},
		},
	})
	if err != nil {
		log.Fatalf("Failed to create serverless index: %v", err)
	} else {
		fmt.Printf("Successfully created serverless index: %v", index.Name)
	}

	return &PineconeClient{
		client: pc,
		index:  index,
	}, nil
}

// QuerySimilar ищет похожие векторы в Pinecone
func (p *PineconeClient) QuerySimilar(userID int64, queryVector []float32, topK int) ([]MemoryRecord, error) {
	ctx := context.Background()

	// Формируем фильтр метаданных в соответствии с официальным API
	filter := map[string]interface{}{
		"user_id": map[string]interface{}{
			"$eq": userID,
		},
	}

	// Создаем запрос в соответствии с официальным API
	queryRequest := pinecone.QueryByVectorIdRequest{
		Vector:          queryVector,
		TopK:            int32(topK),
		Filter:          filter,
		IncludeMetadata: true,
		IncludeValues:   false,
	}

	// Выполняем запрос
	resp, err := p.index.Query(ctx, &queryRequest)
	if err != nil {
		return nil, fmt.Errorf("ошибка запроса к Pinecone: %w", err)
	}

	// Преобразуем результат в наши структуры
	var records []MemoryRecord
	for _, match := range resp.Matches {
		record := MemoryRecord{
			ID:     match.ID,
			UserID: userID,
		}

		// Извлекаем текст из метаданных
		if metadata := match.Metadata; metadata != nil {
			if textValue, exists := metadata["text"]; exists {
				if textStr, ok := textValue.(string); ok {
					record.Text = textStr
				}
			}
		}

		records = append(records, record)
	}

	log.Printf("🔍 Найдено %d записей в памяти для пользователя %d", len(records), userID)
	return records, nil
}

// SaveMemory сохраняет запись в Pinecone
func (p *PineconeClient) SaveMemory(record MemoryRecord) error {
	ctx := context.Background()

	// Подготавливаем метаданные
	metadata := map[string]interface{}{
		"user_id": record.UserID,
		"text":    record.Text,
	}

	// Создаем вектор для сохранения
	vector := pinecone.Vector{
		ID:       fmt.Sprintf("%d_%d", record.UserID, time.Now().UnixNano()),
		Values:   record.Vector,
		Metadata: metadata,
	}

	// Создаем Upsert-запрос
	upsertRequest := pinecone.UpsertRequest{
		Vectors: []pinecone.Vector{vector},
	}

	// Выполняем upsert операцию
	_, err := p.index.Upsert(ctx, &upsertRequest)
	if err != nil {
		return fmt.Errorf("ошибка сохранения в Pinecone: %w", err)
	}

	log.Printf("💾 Сохранена запись в память для пользователя %d", record.UserID)
	return nil
}

// Close закрывает клиент
func (p *PineconeClient) Close() error {
	// В официальном SDK нет явного закрытия соединения
	return nil
}
