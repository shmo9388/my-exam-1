import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

chars = "abcdefghijklmnopqrstuvwxyz"
char_list = [i for i in chars]
n_letters = len(char_list)

n_layers = 1

five_words = ['basic', 'beach', 'below', 'black',
'brown', 'carry', 'cream',
'drink', 'error', 'event', 'exist', 'first',
'funny', 'guess', 'human', 'image',
'large', 'magic', 'mouse', 'night', 'noise',
'ocean', 'often', 'order', 'peace',
'phone', 'print', 'quiet', 'reach', 'rough',
'round', 'scene', 'score', 'sense',
'skill', 'sleep', 'small', 'storm', 'table',
'think', 'touch', 'twice', 'until',
'upset', 'voice', 'waste', 'watch', 'white',
'woman', 'young']
n_five_words = len(five_words)

sequence_length = 4

# 문자를 원-핫 벡터로 변환 (입력 데이터 생성용)
def word_to_onehot(string):
    one_hot = np.array([]).reshape(0, n_letters)
    for i in string:
        idx = char_list.index(i)
        zero = np.zeros(shape=n_letters, dtype=int)
        zero[idx] = 1
        one_hot = np.vstack([one_hot, zero])
    return one_hot

# 원-핫 벡터를 다시 문자로 변환 (결과 확인용)
def onehot_to_word(onehot_1):
    onehot = torch.Tensor.numpy(onehot_1)
    return char_list[onehot.argmax()]

# ==========================================
# [시험 포인트] Bi-directional RNN 모델 정의
# ==========================================
class myBiRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layer):
        super(myBiRNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layer = num_layer
        
        # 1. 양방향 설정: bidirectional=True 속성을 추가합니다.
        # 이로 인해 순방향(Forward)과 역방향(Backward)의 정보가 결합됩니다.
        self.rnn = nn.RNN(input_size=input_size, 
                          hidden_size=hidden_size, 
                          num_layers=num_layer,
                          bidirectional=True) # <- 핵심 변경점
        
        # 2. 선형 계층(Linear Layer) 추가
        # Bi-RNN은 순방향과 역방향의 hidden state를 이어붙여서(concat) 출력합니다.
        # 따라서 RNN 계층의 결과물 차원은 (hidden_size * 2)가 됩니다.
        # 이를 최종 분류할 클래스 개수(알파벳 개수: n_letters)로 다시 줄여주어야 합니다.
        self.fc = nn.Linear(hidden_size * 2, input_size) 

    def forward(self, x, hidden):
        # rnn_out 형태: (seq_length, batch_size, hidden_size * 2)
        rnn_out, hidden = self.rnn(x, hidden)
        
        # 늘어난 차원(hidden_size * 2)을 알파벳 개수 차원으로 축소합니다.
        out = self.fc(rnn_out)
        return out, hidden

    def init_hidden(self):
        # 3. 초기 은닉상태 차원 변경
        # Bi-RNN의 초기 은닉 상태는 (num_layers * num_directions, batch_size, hidden_size) 형태를 가집니다.
        # 양방향이므로 num_directions = 2 입니다.
        return torch.zeros(self.num_layer * 2, 1, self.hidden_size) # <- 핵심 변경점

def main():
    # 파라미터 세팅
    n_hidden = 26 
    lr = 0.001
    epochs = 900

    # 변경된 Bi-RNN 모델 인스턴스화
    model = myBiRNN(n_letters, n_hidden, n_layers)

    loss_func = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=300, gamma=0.1)

    # 1. 학습(Training) 과정
    for i in range(epochs):
        total_loss = 0
        for j in range(n_five_words):
            string = five_words[j]
            one_hot = torch.from_numpy(word_to_onehot(string)).type_as(torch.FloatTensor())
            
            # 기울기 초기화 (배치마다 혹은 샘플마다 해줘야 함)
            model.zero_grad()
            
            # 모델의 은닉 상태를 0으로 초기화 (새 단어 시작)
            hidden = model.init_hidden()
            
            # 입력 데이터: 5글자 중 처음 4개 문자 (예: b a s i)
            input = one_hot[0:-1]
            input = torch.unsqueeze(input, 1) # (seq_len, batch_size, input_size) 형태로 맞춤
            
            # 타겟 데이터: 5글자 중 뒤 4개 문자 (예: a s i c)
            target = np.argmax(one_hot[1:], axis=1)

            # 순전파 (Forward Propagation)
            output, hidden = model(input, hidden)
            
            # 손실 계산 (예측값과 타겟값 비교)
            loss = loss_func(output.squeeze(1), target)
            
            # 역전파 (Backward Propagation) - 기울기 계산
            loss.backward()
            
            # 가중치 업데이트
            optimizer.step()

        if i % 10 == 0:
            print('epoch %d' % i)
            print(loss)

        scheduler.step()

    # 모델 저장 및 불러오기
    torch.save(model.state_dict(), 'trained_birnn.pth')
    model.load_state_dict(torch.load('trained_birnn.pth'))

    # 2. 평가(Evaluation/Testing) 과정
    # with torch.no_grad(): 는 평가 시 기울기(gradient) 계산을 비활성화하여 메모리를 아껴줍니다.
    with torch.no_grad():
        total = 0
        positive = 0
        total_text = 0
        positive_text = 0
        
        for i in range(n_five_words):
            string = five_words[i]
            one_hot = torch.from_numpy(word_to_onehot(string)).type_as(torch.FloatTensor())
            hidden = model.init_hidden()

            input = one_hot[0:-1]
            input = torch.unsqueeze(input, 1)
            target = np.argmax(one_hot[1:], axis=1)
            
            output, hidden = model(input, hidden)
            output = output.squeeze(1)

            output_string = string[0] # 첫 글자는 그대로 가져옴
            
            # 시퀀스 길이만큼 결과 확인
            for j in range(output.size()[0]):
                output_string += onehot_to_word(output[j].data)
                total_text += 1
                
                # 각 문자가 정답과 일치하는지 확인 (문자 단위 정확도 측정용)
                if string[j+1] == output_string[-1]:
                    positive_text += 1
            
            total += 1
            # 마지막 문자가 일치하는지 확인 (단어 예측 정확도 측정용)
            if string[-1] == output_string[-1]:
                positive += 1

            print('%d GT:%s OUT:%s' % (i+1, string, output_string))

        print('final text accuracy %d/%d (%.4f)' % (positive, total, positive/total))
        print('whole text accuracy %d/%d (%.4f)' % (positive_text, total_text, positive_text / total_text))

if __name__ == '__main__':
    main()
