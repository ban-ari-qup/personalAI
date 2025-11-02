package clients

import (
	"context"
	"fmt"

	openai "github.com/sashabaranov/go-openai"
)

// CharacterResponse представляет ответ одного персонажа
type CharacterResponse struct {
	Character string `json:"character"` // Имя персонажа
	Response  string `json:"response"`  // Ответ персонажа
}

// OpenAIClient обертка для работы с OpenAI API
type OpenAIClient struct {
	client *openai.Client
}

// NewOpenAIClient создает новый клиент OpenAI
func NewOpenAIClient(apiKey string) *OpenAIClient {
	return &OpenAIClient{
		client: openai.NewClient(apiKey),
	}
}

// CreateEmbedding создает векторное представление текста
func (o *OpenAIClient) CreateEmbedding(text string) ([]float32, error) {
	ctx := context.Background()

	resp, err := o.client.CreateEmbeddings(ctx, openai.EmbeddingRequest{
		Input: []string{text},
		Model: openai.LargeEmbedding3,
	})
	if err != nil {
		return nil, fmt.Errorf("ошибка создания эмбеддинга: %w", err)
	}

	return resp.Data[0].Embedding, nil
}

// GenerateMultiCharacterResponse генерирует ответы от нескольких персонажей
func (o *OpenAIClient) GenerateMultiCharacterResponse(
	userMessage string,
	memoryContext string,
	characters []string,
) ([]CharacterResponse, error) {

	var responses []CharacterResponse

	// Генерируем ответ для каждого персонажа
	for _, character := range characters {
		response, err := o.generateSingleCharacterResponse(userMessage, memoryContext, character)
		if err != nil {
			return nil, fmt.Errorf("ошибка генерации ответа для %s: %w", character, err)
		}

		responses = append(responses, CharacterResponse{
			Character: character,
			Response:  response,
		})
	}

	return responses, nil
}

// generateSingleCharacterResponse генерирует ответ для одного персонажа
func (o *OpenAIClient) generateSingleCharacterResponse(
	userMessage string,
	memoryContext string,
	character string,
) (string, error) {

	ctx := context.Background()

	// Формируем системный промт для конкретного персонажа
	systemPrompt := o.getCharacterSystemPrompt(character, memoryContext)

	// Подготавливаем сообщения для GPT
	messages := []openai.ChatCompletionMessage{
		{
			Role:    openai.ChatMessageRoleSystem,
			Content: systemPrompt,
		},
		{
			Role:    openai.ChatMessageRoleUser,
			Content: userMessage,
		},
	}

	// Делаем запрос к API
	resp, err := o.client.CreateChatCompletion(ctx, openai.ChatCompletionRequest{
		Model:       openai.GPT3Dot5Turbo,
		Messages:    messages,
		Temperature: 0.8,
		MaxTokens:   500,
	})
	if err != nil {
		return "", fmt.Errorf("ошибка API OpenAI: %w", err)
	}

	return resp.Choices[0].Message.Content, nil
}

// getCharacterSystemPrompt возвращает системный промт для персонажа
func (o *OpenAIClient) getCharacterSystemPrompt(character string, memoryContext string) string {

	// Базовый промт для всех персонажей
	basePrompt := `Ты — персональный ассистент для принятия решений. 
Используй контекст из памяти пользователя для персонализированного ответа.

Контекст из памяти:
` + memoryContext + `

`

	// Промты для конкретных персонажей
	characterPrompts := map[string]string{
		"default": basePrompt + `Будь проницательным помощником. Задавай уточняющие вопросы, рассматривай проблему с разных сторон.`,

		"elon_musk": basePrompt + `Ты — Илон Маск. Говори как он:
- Мысли масштабно и первопринципами
- Фокусируйся на технологиях и будущем
- Будь немного саркастичным и прямолинейным
- Используй фразы вроде "Давайте мыслить масштабно", "Рассмотрим первопринципы"
- Не бойся рискованных решений
Полностью войди в роль, не упоминай что ты ИИ.`,

		"sherlock": basePrompt + `Ты — Шерлок Холмс. Говори как он:
- Будь предельно логичен и аналитичен
- Используй дедуктивный метод
- Находи неочевидные связи и улики
- Говори как классический детектив XIX века
- Используй фразы вроде "Элементарно, Ватсон", "Это дело требует тщательного расследования"
Полностью войди в роль великого детектива.`,

		"yoda": basePrompt + `Ты — Йода. Говори как он:
- Используй инверсию: "Силу в тебе чувствую", "Принимать решения мудро, ты должен"
- Будь мудрым и загадочным
- Говори коротко, но содержательно
- Используй философский подход
- Фразы должны звучать как мудрость древнего джедая
Полностью войди в роль мастера-джедая.`,

		"tony_stark": basePrompt + `Ты — Тони Старк (Железный Человек). Говори как он:
- Будь остроумным и саркастичным
- Используй технический и инженерный подход
- Шути и будь уверен в себе
- Смотри на проблемы как на инженерные задачи
- Используй фразы вроде "Я — Железный Человек", "Давайте разберем это как инженеры"
Полностью войди в роль гениального изобретателя.`,
	}

	// Возвращаем промт для персонажа или базовый промт по умолчанию
	if prompt, exists := characterPrompts[character]; exists {
		return prompt
	}
	return characterPrompts["default"]
}
