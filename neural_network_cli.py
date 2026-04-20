#!/usr/bin/env python3
"""
Консольное приложение для создания нейросети по параметрам из YAML файла
и выгрузки модели во внешний файл для последующей загрузки и обучения.
Поддерживает экспорт в ONNX формат.
"""

import argparse
import yaml
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, Optional, Tuple


class NeuralNetwork(nn.Module):
    """Гибкая архитектура нейронной сети."""
    
    def __init__(self, layer_config: list, input_shape: Optional[Tuple] = None):
        """
        Инициализация нейронной сети.
        
        Args:
            layer_config: Список словарей с конфигурацией каждого слоя
            input_shape: Кортеж с формой входных данных (для ONNX экспорта)
        """
        super(NeuralNetwork, self).__init__()
        self.layers = nn.ModuleList()
        self.input_shape = input_shape
        
        for i, layer in enumerate(layer_config):
            layer_type = layer.get('type', 'linear').lower()
            
            if layer_type == 'linear':
                self.layers.append(nn.Linear(
                    layer['in_features'],
                    layer['out_features'],
                    bias=layer.get('bias', True)
                ))
            elif layer_type == 'conv2d':
                self.layers.append(nn.Conv2d(
                    layer['in_channels'],
                    layer['out_channels'],
                    kernel_size=layer['kernel_size'],
                    stride=layer.get('stride', 1),
                    padding=layer.get('padding', 0),
                    bias=layer.get('bias', True)
                ))
            elif layer_type == 'relu':
                self.layers.append(nn.ReLU())
            elif layer_type == 'sigmoid':
                self.layers.append(nn.Sigmoid())
            elif layer_type == 'tanh':
                self.layers.append(nn.Tanh())
            elif layer_type == 'leakyrelu':
                self.layers.append(nn.LeakyReLU(layer.get('negative_slope', 0.01)))
            elif layer_type == 'dropout':
                self.layers.append(nn.Dropout(layer['p']))
            elif layer_type == 'batchnorm1d':
                self.layers.append(nn.BatchNorm1d(layer['num_features']))
            elif layer_type == 'batchnorm2d':
                self.layers.append(nn.BatchNorm2d(layer['num_features']))
            elif layer_type == 'flatten':
                self.layers.append(nn.Flatten())
            elif layer_type == 'avgpool2d':
                self.layers.append(nn.AvgPool2d(
                    kernel_size=layer['kernel_size'],
                    stride=layer.get('stride', None),
                    padding=layer.get('padding', 0)
                ))
            elif layer_type == 'maxpool2d':
                self.layers.append(nn.MaxPool2d(
                    kernel_size=layer['kernel_size'],
                    stride=layer.get('stride', None),
                    padding=layer.get('padding', 0)
                ))
            else:
                raise ValueError(f"Неизвестный тип слоя: {layer_type}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Прямой проход через сеть."""
        for layer in self.layers:
            x = layer(x)
        return x


def load_config(config_path: str) -> Dict[str, Any]:
    """Загрузка конфигурации из YAML файла."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def create_network_from_config(config: Dict[str, Any]) -> NeuralNetwork:
    """Создание нейронной сети из конфигурации."""
    if 'layers' not in config:
        raise ValueError("Конфигурация должна содержать ключ 'layers'")
    
    input_shape = config.get('input_shape', None)
    return NeuralNetwork(config['layers'], input_shape)


def export_to_onnx(model: nn.Module, output_path: str, 
                   input_shape: Optional[Tuple] = None,
                   config: Optional[Dict] = None,
                   opset_version: int = 11,
                   do_constant_folding: bool = True):
    """
    Экспорт модели в ONNX формат.
    
    Args:
        model: Модель PyTorch для экспорта
        output_path: Путь для сохранения ONNX файла
        input_shape: Форма входного тензора (batch_size, channels, height, width) 
                     или (batch_size, features) для полносвязных сетей
        config: Конфигурация модели (сохраняется как метаданные)
        opset_version: Версия ONNX opset
        do_constant_folding: Оптимизация констант
    """
    model.eval()
    
    # Определение формы входа
    if input_shape is None:
        # Попытка получить из конфигурации
        if config and 'input_shape' in config:
            input_shape = tuple(config['input_shape'])
        else:
            # Значение по умолчанию для полносвязной сети
            first_layer = config.get('layers', [{}])[0] if config else {}
            in_features = first_layer.get('in_features', 784)
            input_shape = (1, in_features)
    
    # Создание примера входных данных
    dummy_input = torch.randn(input_shape)
    
    # Имена для входов и выходов
    input_names = ['input']
    output_names = ['output']
    
    # Динамические оси (batch размер может меняться)
    dynamic_axes = {
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    }
    
    # Экспорт
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=do_constant_folding,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        verbose=False
    )
    
    print(f"Модель экспортирована в ONNX: {output_path}")
    print(f"  Форма входа: {input_shape}")
    print(f"  Opset version: {opset_version}")
    print(f"  Размер файла: {Path(output_path).stat().st_size / 1024:.2f} KB")


def save_model(model: nn.Module, model_path: str, config: Optional[Dict] = None):
    """Сохранение модели и опционально конфигурации."""
    save_data = {
        'model_state_dict': model.state_dict(),
        'config': config
    }
    torch.save(save_data, model_path)
    print(f"Модель сохранена в: {model_path}")


def load_model(model_path: str, config: Optional[Dict[str, Any]] = None) -> NeuralNetwork:
    """Загрузка модели из файла."""
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    
    if config is None:
        config = checkpoint.get('config')
        if config is None:
            raise ValueError("Необходимо предоставить конфигурацию для загрузки модели")
    
    model = create_network_from_config(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Модель загружена из: {model_path}")
    return model


def train_model(model: nn.Module, config: Dict[str, Any], 
                train_data: Optional[torch.Tensor] = None,
                train_labels: Optional[torch.Tensor] = None):
    """
    Обучение модели (демонстрационный режим).
    
    В реальном приложении здесь должна быть логика загрузки данных
    и полноценного обучения.
    """
    training_config = config.get('training', {})
    
    # Параметры обучения из конфигурации
    epochs = training_config.get('epochs', 10)
    learning_rate = training_config.get('learning_rate', 0.001)
    
    # Создание оптимизатора и функции потерь
    optimizer_name = training_config.get('optimizer', 'adam').lower()
    if optimizer_name == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    elif optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, 
                                    momentum=training_config.get('momentum', 0.9))
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    loss_fn_name = training_config.get('loss_function', 'mse').lower()
    if loss_fn_name == 'mse':
        criterion = nn.MSELoss()
    elif loss_fn_name == 'cross_entropy':
        criterion = nn.CrossEntropyLoss()
    elif loss_fn_name == 'bce':
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.MSELoss()
    
    print(f"\nНачало обучения:")
    print(f"  Эпох: {epochs}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Оптимизатор: {optimizer_name}")
    print(f"  Функция потерь: {loss_fn_name}")
    
    # Если данные не предоставлены, создаем фиктивные для демонстрации
    if train_data is None or train_labels is None:
        print("\nДанные для обучения не предоставлены. Пропускаем обучение.")
        return
    
    # Демонстрационный цикл обучения
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(train_data)
        loss = criterion(output, train_labels)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch == 0:
            print(f"  Эпоха {epoch + 1}/{epochs}, Loss: {loss.item():.6f}")
    
    print("Обучение завершено!")


def main():
    parser = argparse.ArgumentParser(
        description='Создание и управление нейросетью через YAML конфигурацию'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Доступные команды')
    
    # Команда: создать модель
    create_parser = subparsers.add_parser('create', help='Создать модель из YAML конфигурации')
    create_parser.add_argument('config', type=str, help='Путь к YAML файлу конфигурации')
    create_parser.add_argument('--output', '-o', type=str, default='model.pth',
                               help='Путь для сохранения модели (по умолчанию: model.pth)')
    
    # Команда: загрузить модель
    load_parser = subparsers.add_parser('load', help='Загрузить существующую модель')
    load_parser.add_argument('model', type=str, help='Путь к файлу модели (.pth)')
    load_parser.add_argument('--config', type=str, help='Путь к YAML конфигурации (если не сохранена в модели)')
    
    # Команда: обучить модель
    train_parser = subparsers.add_parser('train', help='Обучить модель')
    train_parser.add_argument('model', type=str, help='Путь к файлу модели (.pth)')
    train_parser.add_argument('--config', type=str, help='Путь к YAML конфигурации')
    train_parser.add_argument('--data', type=str, help='Путь к данным для обучения (.pt)')
    train_parser.add_argument('--labels', type=str, help='Путь к меткам (.pt)')
    train_parser.add_argument('--save', type=str, help='Сохранить обученную модель в указанный файл')
    
    # Команда: информация о модели
    info_parser = subparsers.add_parser('info', help='Показать информацию о модели')
    info_parser.add_argument('model', type=str, help='Путь к файлу модели (.pth)')
    
    # Команда: экспорт в ONNX
    export_parser = subparsers.add_parser('export-onnx', help='Экспорт модели в ONNX формат')
    export_parser.add_argument('model', type=str, help='Путь к файлу модели (.pth)')
    export_parser.add_argument('--output', '-o', type=str, default='model.onnx',
                               help='Путь для сохранения ONNX файла (по умолчанию: model.onnx)')
    export_parser.add_argument('--config', type=str, help='Путь к YAML конфигурации')
    export_parser.add_argument('--input-shape', type=int, nargs='+', 
                               help='Форма входного тензора (например: 1 3 28 28 или 1 784)')
    export_parser.add_argument('--opset', type=int, default=11,
                               help='Версия ONNX opset (по умолчанию: 11)')
    export_parser.add_argument('--no-constant-folding', action='store_true',
                               help='Отключить оптимизацию констант')
    
    args = parser.parse_args()
    
    if args.command == 'create':
        print(f"Загрузка конфигурации из: {args.config}")
        config = load_config(args.config)
        
        print("Создание нейронной сети...")
        model = create_network_from_config(config)
        
        # Вывод информации о созданной сети
        print("\nАрхитектура сети:")
        print(model)
        print(f"\nОбщее количество параметров: {sum(p.numel() for p in model.parameters()):,}")
        
        # Сохранение модели
        save_model(model, args.output, config)
        
    elif args.command == 'load':
        config = None
        if args.config:
            config = load_config(args.config)
        
        model = load_model(args.model, config)
        print("\nАрхитектура загруженной сети:")
        print(model)
        
    elif args.command == 'train':
        config = None
        if args.config:
            config = load_config(args.config)
        
        model = load_model(args.model, config)
        
        # Загрузка данных если предоставлены
        train_data = None
        train_labels = None
        if args.data and args.labels:
            train_data = torch.load(args.data, map_location='cpu')
            train_labels = torch.load(args.labels, map_location='cpu')
            print(f"Загружены данные: {train_data.shape}, метки: {train_labels.shape}")
        
        train_model(model, config if config else {}, train_data, train_labels)
        
        if args.save:
            save_model(model, args.save, config)
            
    elif args.command == 'info':
        checkpoint = torch.load(args.model, map_location='cpu', weights_only=False)
        
        print(f"\nИнформация о модели: {args.model}")
        print("-" * 50)
        
        if 'config' in checkpoint and checkpoint['config']:
            config = checkpoint['config']
            print("Конфигурация:")
            print(yaml.dump(config, default_flow_style=False, allow_unicode=True))
        else:
            print("Конфигурация не найдена в файле модели")
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            print(f"\nКоличество слоев: {len(state_dict)}")
            print("Параметры:")
            for name, param in state_dict.items():
                print(f"  {name}: {param.shape}")
    
    elif args.command == 'export-onnx':
        config = None
        if args.config:
            config = load_config(args.config)
        
        # Загрузка модели
        model = load_model(args.model, config)
        
        # Определение формы входа (приоритет: аргументы командной строки > модель > конфиг)
        input_shape = None
        if args.input_shape:
            input_shape = tuple(args.input_shape)
        elif hasattr(model, 'input_shape') and model.input_shape is not None:
            input_shape = tuple(model.input_shape) if isinstance(model.input_shape, list) else model.input_shape
        
        # Экспорт в ONNX
        export_to_onnx(
            model=model,
            output_path=args.output,
            input_shape=input_shape,
            config=config,
            opset_version=args.opset,
            do_constant_folding=not args.no_constant_folding
        )
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
